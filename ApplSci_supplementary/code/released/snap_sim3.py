#!/usr/bin/env python3
"""
snap_sim2.py -- block-level snapshot simulator for RanSMAP write traces.

Replaces snap_sim.py. Differences that matter:

  * permanent loss is actually computed (snap_sim.py never filled `destroyed`,
    so `perm` was always 0 for P0/P1/P2);
  * protection can start at an arbitrary time (tau_1 trigger), not only at the
    beginning of the execution, so the two-stage policy can be simulated here;
  * periodic snapshots release old copies when only K are retained;
  * block bookkeeping uses chunked bitmaps, so a 13 GB SDelete trace runs in
    seconds instead of iterating 28 M blocks in Python;
  * MB is 1e6 bytes everywhere, matching dmg() in exp_award.py
    (snap_sim.py used 1048576 -- a 4.9 % discrepancy between scripts).

POLICIES
  none          no protection at all; every overwrite is permanent loss
  cont          copy-on-write from the first event of the execution
  trig          copy-on-write from arm_time (+ delay); this is stage 1 at tau_1
  per:T         incremental snapshot every T seconds, K retained
  adapt:T       per:T until arm_time, continuous CoW afterwards

RETENTION
  first         keep only the first pre-image of each block (cheap)
  full          keep the pre-image of every write (snap_sim.py P0)

USAGE
  python snap_sim2.py ~/doan_ransomware/ransmap/dataset --policy trig \
      --arm-csv arm_times.csv --delay 0.5 --retention first --out cost.csv
  python snap_sim2.py --selftest
"""

import argparse, csv, math, os, sys
from collections import defaultdict

import numpy as np

BLOCK = 512           # bytes per LBA unit
MB = 1e6
CHUNK_BITS = 20       # 1 M blocks (= 512 MB of address space) per chunk


class BlockSet:
    """Sparse boolean set over LBAs, chunked so huge address spaces stay cheap."""

    __slots__ = ("chunks",)

    def __init__(self):
        self.chunks = {}

    def _chunk(self, idx):
        c = self.chunks.get(idx)
        if c is None:
            c = np.zeros(1 << CHUNK_BITS, dtype=bool)
            self.chunks[idx] = c
        return c

    def add_range_count_new(self, lba, n):
        """Mark [lba, lba+n) as present; return how many were newly added."""
        new = 0
        end = lba + n
        while lba < end:
            ci = lba >> CHUNK_BITS
            off = lba - (ci << CHUNK_BITS)
            take = min(end - lba, (1 << CHUNK_BITS) - off)
            c = self._chunk(ci)
            seg = c[off:off + take]
            new += take - int(np.count_nonzero(seg))
            seg[:] = True
            lba += take
        return new

    def clear(self):
        self.chunks.clear()


def _norm(p):
    return os.path.normpath(os.path.abspath(os.path.expanduser(p.strip())))


def _tail(p):
    """Hai thanh phan cuoi: '.../Conti/run0' -> 'Conti/run0'."""
    parts = _norm(p).split(os.sep)
    return os.sep.join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def load_writes(path):
    """ata_write.csv -> (t, lba, size) sorted by time. Columns: sec, nsec, lba, size, ..."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            try:
                rows.append((float(r[0]) + float(r[1]) * 1e-9, int(r[2]), int(r[3])))
            except (ValueError, IndexError):
                continue
    rows.sort()
    return rows


def simulate(writes, policy="cont", arm_time=None, delay=0.0,
             period=5.0, keep=1, retention="first", onset=None, rel=True,
             kill_time=None):
    """Returns dict with MB figures for one execution.

    perm    bytes of distinct blocks overwritten while unprotected (from onset)
    shadow  bytes of pre-images retained at the end of the execution
    peak    largest shadow volume held at any moment (what the disk must absorb)
    total   bytes written
    """
    if not writes:
        return dict(perm=0.0, shadow=0.0, peak=0.0, total=0.0,
                    armed=False, arm_t=None)

    t0 = writes[0][0]
    # arm_time / onset are measured FROM THE START OF THE TRACE (seconds), while
    # timestamps in ata_write.csv are absolute -- t0 must be added, otherwise the
    # snapshot starts at the first record and 'trig' degenerates into 'cont'.
    base = t0 if rel else 0.0
    onset = t0 if onset is None else base + onset

    # tau_2: the process is terminated -- no write after this point occurs
    kill = math.inf if kill_time is None else base + kill_time + delay

    if policy == "none":
        arm = math.inf
    elif policy == "kill":
        arm = math.inf                      # mot tang: chi dung, khong snapshot
    elif policy == "cont":
        arm = -math.inf
    elif policy in ("trig", "adapt", "two"):
        arm = math.inf if arm_time is None else base + arm_time + delay
    elif policy == "per":
        arm = -math.inf
    else:
        raise ValueError(policy)

    periodic = policy == "per" or policy == "adapt"
    next_snap = t0 + period if periodic else math.inf

    lost = BlockSet()        # blocks overwritten with no pre-image kept
    retained = BlockSet()    # blocks whose pre-image is held in the current snapshot
    gens = []                # bytes held by each retained past generation
    gen_cur = 0.0            # bytes added since the last snapshot rotation

    # Recoverability depends on the FIRST write to each block.
    # The clean image of block p lives only in the generation where p was first
    # written. Once that generation is released, the surviving image is the
    # ENCRYPTED one -> permanent loss. The old accounting missed this and always
    ever = BlockSet()        # moi block da tung bi ghi
    gen_first = []           # byte cua block ghi-lan-dau trong tung the he con giu
    first_cur = 0.0          # byte cua block ghi-lan-dau trong the he hien tai
    perm = total = 0.0
    peak = 0.0
    armed = False
    arm_t = None

    killed = False
    kill_t = None
    for t, lba, size in writes:
        if t >= kill:
            killed, kill_t = True, t
            break                            # tien trinh da bi dung
        total += size
        n = max(1, math.ceil(size / BLOCK))
        per = size / n

        # periodic rotation: a new generation starts, generations beyond K drop
        while periodic and t >= next_snap and not (policy == "adapt" and t >= arm):
            gens.append(gen_cur)
            gen_cur = 0.0
            gen_first.append(first_cur)
            first_cur = 0.0
            while len(gens) > keep:
                gens.pop(0)
            while len(gen_first) > keep:
                perm += gen_first.pop(0)     # anh sach het han -> mat vinh vien
            retained.clear()
            next_snap += period

        protected = t >= arm
        if policy == "per":
            protected = True
        if policy == "adapt":
            protected = True

        if not protected:
            if t >= onset:
                perm += lost.add_range_count_new(lba, n) * per
            continue

        if not armed:
            armed, arm_t = True, t

        if t >= onset:
            first_cur += ever.add_range_count_new(lba, n) * per
        else:
            ever.add_range_count_new(lba, n)

        if retention == "full":
            gen_cur += n * per
            retained.add_range_count_new(lba, n)
        else:
            gen_cur += retained.add_range_count_new(lba, n) * per
        peak = max(peak, sum(gens) + gen_cur)

    cur_bytes = sum(gens) + gen_cur
    gap = (kill_t - arm_t) if (killed and armed and arm_t is not None) else None
    return dict(perm=perm / MB, shadow=cur_bytes / MB, peak=peak / MB,
                total=total / MB, armed=armed, arm_t=arm_t,
                killed=killed, kill_t=kill_t, gap=gap)


# --------------------------------------------------------------------- tests
def _selftest():
    ok = True

    def check(name, got, want, tol=1e-9):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  {'ok ' if good else 'FAIL'} {name}: got {got:.6f} want {want:.6f}")

    # one 4096-byte write = 8 blocks
    w = [(0.0, 100, 4096)]
    r = simulate(w, "none")
    check("none: perm = written", r["perm"], 4096 / MB)
    check("none: shadow = 0", r["shadow"], 0.0)

    r = simulate(w, "cont")
    check("cont: perm = 0", r["perm"], 0.0)
    check("cont: shadow = one copy", r["shadow"], 4096 / MB)

    # same block written twice
    w2 = [(0.0, 100, 4096), (1.0, 100, 4096)]
    check("first-version: one copy", simulate(w2, "cont")["shadow"], 4096 / MB)
    check("full-version: two copies",
          simulate(w2, "cont", retention="full")["shadow"], 8192 / MB)

    # trigger halfway: first write unprotected, second protected
    r = simulate(w2, "trig", arm_time=0.5)
    check("trig: perm = first write", r["perm"], 4096 / MB)
    check("trig: shadow = second write", r["shadow"], 4096 / MB)

    # the same block lost twice counts once (distinct blocks, not bytes written)
    r = simulate([(0.0, 100, 4096), (0.1, 100, 4096)], "trig", arm_time=99)
    check("perm counts distinct blocks once", r["perm"], 4096 / MB)

    # delay pushes protection past the second write (two distinct blocks)
    w2b = [(0.0, 100, 4096), (1.0, 200, 4096)]
    r = simulate(w2b, "trig", arm_time=0.5, delay=1.0)
    check("delay: both writes lost", r["perm"], 8192 / MB)

    # onset: writes before onset are not the ransomware's damage
    r = simulate(w2, "trig", arm_time=99, onset=0.5)
    check("onset filters early writes", r["perm"], 4096 / MB)

    # periodic with keep=1: each period re-copies, old generation released
    w3 = [(0.0, 100, 4096), (10.0, 200, 4096), (20.0, 300, 4096)]
    r = simulate(w3, "per", period=5.0, keep=1)
    check("per keep=1: only last generation held", r["shadow"], 4096 / MB)
    # keep=3 holds the last three generations; the t=0 copy has already aged out
    r = simulate(w3, "per", period=5.0, keep=3)
    check("per keep=3: last generations held", r["shadow"], 2 * 4096 / MB)

    # -------- mat vinh vien duoi chinh sach dinh ky (loi cu: luon bang 0) ----
    # ghi trang A luc t=0, trang B luc t=12; chu ky 5 s, giu 1 the he.
    # A's clean image sits in generation [0,5) -> released on the second rotation => lost.
    w4 = [(0.0, 0, 4096), (12.0, 8, 4096)]
    r = simulate(w4, "per", period=5.0, keep=1)
    check("per keep=1: anh sach het han thi mat", r["perm"], 4096 / MB)
    r = simulate(w4, "per", period=5.0, keep=99)
    check("per giu du the he: khong mat", r["perm"], 0.0)
    # rewriting the SAME page in a later generation adds no further loss
    w5 = [(0.0, 0, 4096), (12.0, 0, 4096), (13.0, 0, 4096)]
    r = simulate(w5, "per", period=5.0, keep=1)
    check("per: ghi de lap lai chi tinh mot lan", r["perm"], 4096 / MB)
    # continuous copy-on-write never loses data
    r = simulate(w4, "cont")
    check("cont: khong mat gi", r["perm"], 0.0)

    # adapt: periodic until arm, continuous afterwards; the last periodic
    # generation is still on disk when the switch happens
    r = simulate(w3, "adapt", period=5.0, keep=1, arm_time=9.0)
    check("adapt: periodic copy + everything after arming", r["shadow"], 3 * 4096 / MB)

    # the trace starts at an absolute timestamp: arm_time must be read as an
    # offset from the trace start, not compared directly against absolute time
    T0 = 1.7e9
    wabs = [(T0 + 0.0, 100, 4096), (T0 + 10.0, 200, 4096)]
    r = simulate(wabs, "trig", arm_time=5.0)
    check("arm_time tinh tu dau trace: mat ban ghi dau", r["perm"], 4096 / MB)
    check("arm_time tinh tu dau trace: giu ban ghi sau", r["shadow"], 4096 / MB)
    r = simulate(wabs, "trig", arm_time=T0 + 5.0, rel=False)
    check("--abs-time: dung dau thoi gian tuyet doi", r["perm"], 4096 / MB)

    # tau_2: the process is terminated -> writes after it do not occur
    wk = [(0.0, 100, 4096), (10.0, 200, 4096)]
    r = simulate(wk, "kill", kill_time=5.0)
    check("kill: chi mat ghi truoc khi dung", r["perm"], 4096 / MB)
    check("kill: ghi sau khi dung bi bo", r["total"], 4096 / MB)

    # two-stage: loss before tau_1, pre-images retained between tau_1 and tau_2
    w2s = [(0.0, 100, 4096), (3.0, 200, 4096), (10.0, 300, 4096)]
    r = simulate(w2s, "two", arm_time=2.0, kill_time=5.0)
    check("two: mat = ghi truoc tau_1", r["perm"], 4096 / MB)
    check("two: giu ban sao giua hai nguong", r["shadow"], 4096 / MB)
    check("two: ghi sau tau_2 khong xay ra", r["total"], 2 * 4096 / MB)
    ok_gap = r["gap"] is not None and abs(r["gap"] - 7.0) < 1e-9
    print(f"  {'ok ' if ok_gap else 'FAIL'} two: khoang cach hai tang = 7s "
          f"(got {r['gap']})")
    ok &= ok_gap

    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", help="directory tree containing ata_write.csv")
    ap.add_argument("--policy", default="cont",
                    choices=["none", "cont", "trig", "per", "adapt",
                             "kill", "two"])
    ap.add_argument("--retention", default="first", choices=["first", "full"])
    ap.add_argument("--period", type=float, default=5.0)
    ap.add_argument("--keep", type=int, default=1)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--arm-csv", help="CSV: run_dir,arm_time[,onset] for trig/adapt")
    ap.add_argument("--out", default="snapshot_cost.csv")
    ap.add_argument("--abs-time", dest="abs_time", action="store_true",
                    help="arm_time trong CSV la dau thoi gian tuyet doi "
                         "(mac dinh: tinh tu dau trace)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(_selftest())
    if not a.root:
        ap.error("root is required unless --selftest")

    arm = {}
    onset = {}
    killt = {}
    tail = {}            # hai thanh phan cuoi cua duong dan -> khoa chinh
    if a.arm_csv:
        with open(a.arm_csv, newline="") as f:
            for row in csv.reader(f):
                if not row or row[0].lstrip().startswith("#"):
                    continue
                k = _norm(row[0])
                arm[k] = float(row[1]) if row[1].strip() else None
                if len(row) > 2 and row[2].strip():
                    onset[k] = float(row[2])
                if len(row) > 3 and row[3].strip():
                    killt[k] = float(row[3])
                tail.setdefault(_tail(k), k)
        print(f"{len(arm)} arm time tu {a.arm_csv}", flush=True)

    def lookup(d, table):
        """Look up by absolute path; fall back to a path suffix match."""
        k = _norm(d)
        if k in table:
            return table[k]
        alt = tail.get(_tail(k))
        return table.get(alt) if alt else None

    runs = sorted({os.path.dirname(os.path.join(dp, fn))
                   for dp, _, fs in os.walk(a.root) for fn in fs
                   if fn == "ata_write.csv"})
    print(f"{len(runs)} executions under {a.root}", flush=True)

    agg = defaultdict(list)
    with open(a.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["run", "program", "policy", "retention", "period", "keep",
                     "delay", "perm_MB", "shadow_MB", "peak_MB", "total_MB",
                     "armed", "arm_t", "killed", "kill_t", "gap_s"])
        for d in runs:
            ws = load_writes(os.path.join(d, "ata_write.csv"))
            if not ws:
                continue
            prog = os.path.basename(os.path.dirname(d))
            kt = lookup(d, killt) if a.policy in ("kill", "two") else None
            r = simulate(ws, a.policy, lookup(d, arm), a.delay, a.period,
                         a.keep, a.retention, lookup(d, onset),
                         rel=not a.abs_time, kill_time=kt)
            wr.writerow([d, prog, a.policy, a.retention, a.period, a.keep, a.delay,
                         f"{r['perm']:.4f}", f"{r['shadow']:.4f}", f"{r['peak']:.4f}",
                         f"{r['total']:.4f}", int(r["armed"]),
                         "" if r["arm_t"] is None else f"{r['arm_t']:.4f}",
                         int(r.get("killed", False)),
                         "" if r.get("kill_t") is None else f"{r['kill_t']:.4f}",
                         "" if r.get("gap") is None else f"{r['gap']:.4f}"])
            agg[prog].append(r)

    print(f"\n{'program':12s} {'n':>3s} {'written':>10s} {'perm':>9s} "
          f"{'shadow':>10s} {'peak':>10s}")
    for prog in sorted(agg):
        rs = agg[prog]
        n = len(rs)
        f = lambda k: sum(x[k] for x in rs) / n
        print(f"{prog:12s} {n:3d} {f('total'):9.1f}M {f('perm'):8.1f}M "
              f"{f('shadow'):9.1f}M {f('peak'):9.1f}M")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
