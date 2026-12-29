#!/usr/bin/env python3
"""
make_arm.py -- sinh arm_times.csv cho snap_sim2.py.

Thoi diem kich hoat (tau_1) duoc tinh LAI tu diem so da luu trong
results/<dir>/<model>_<proto>_seed*.npz, dung dung co che cua analyze_all.py:
nguong chon tren cac fold khac (out-of-fold) o muc ngan sach yeu cau, roi lay
cua so dau tien vuot nguong. Nho vay chon duoc bat ky muc ngan sach nao ma
khong phai train lai, va khong phu thuoc file arm_*.csv cu.

Lay TRUNG VI qua cac seed cho tung run, nen mot seed di thuong khong keo lech.

rid trong npz la ten thu muc run ('AESCrypt-20230524_20-18-05'), nen chi can
quet cay du lieu tim thu muc trung ten. Ten trung o nhieu cau hinh phan cung
thi dung cot 'coh' de chon dung nhanh.

USAGE
  python make_arm.py --dir results/batch2 --npz ransmap_ext3.npz \
      --model gbdt --proto fam --budget 0.05 \
      --root ~/doan_ransomware/ransmap/dataset --out arm_times.csv

  python make_arm.py ... --inspect      # chi bao cao, khong ghi file
"""

import argparse, csv, glob, os, re, sys
from collections import defaultdict

import numpy as np

from exp_all import Data, tix, pick_tau

WIN = 0.5  # giay moi cua so

COH_HINT = {
    "orig-i3":  ["i3"],
    "cel-2133": ["celeron", "2133"],
    "cel-1600": ["celeron", "1600"],
}


# ------------------------------------------------------- thoi diem kich hoat
def arm_times(d, score_dir, model, proto, budget, min_frac=0.5):
    """{chi so run: thoi diem kich hoat (giay)} lay trung vi qua cac seed.

    Chi coi mot run la CO kich hoat khi no kich hoat o it nhat min_frac so seed
    da kiem thu no. Neu khong, mot run chi bao nham o 1/10 seed cung bi tinh la
    kich hoat, lam phong chi phi luu tru tren run lanh tinh len nhieu lan.
    """
    pat = os.path.join(score_dir, f"{model}_{proto}_seed*.npz")
    files = sorted(glob.glob(pat))
    if not files:
        print(f"khong co file diem so khop {pat}")
        return None, 0
    per_run = defaultdict(list)
    n_tested = defaultdict(int)
    for f in files:
        z = np.load(f, allow_pickle=True)
        RM, fold = z["RM"], z["fold"]
        peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
        tested = np.where(fold >= 0)[0]
        for k in sorted(set(fold[tested].tolist())):
            te = [i for i in tested if fold[i] == k]
            cal = np.array([i for i in tested if fold[i] != k], int)
            tau = pick_tau(d, RM, peak, cal, budget)
            if tau is None:
                continue
            for i in te:
                n_tested[i] += 1
                j = tix(RM, d.L, i, tau)
                if j >= 0:
                    per_run[i].append(j * WIN)
    out = {i: float(np.median(v)) for i, v in per_run.items()
           if v and len(v) >= min_frac * max(n_tested[i], 1)}
    drop = len(per_run) - len(out)
    if drop:
        print(f"bo {drop} run chi kich hoat o duoi {min_frac:.0%} so seed")
    return out, len(files)


# ------------------------------------------------------------ thu muc run
def index_runs(root):
    idx = defaultdict(list)
    for dp, _, fs in os.walk(root):
        if "ata_write.csv" in fs:
            idx[os.path.basename(dp)].append(dp)
    return idx


def pick(paths, coh):
    if len(paths) == 1 or not coh:
        return paths[0]
    hints = COH_HINT.get(coh, [])
    best, score = paths[0], -1
    for p in paths:
        low = p.lower()
        s = sum(1 for h in hints if h in low)
        if s > score:
            best, score = p, s
    return best


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--model", default="gbdt")
    ap.add_argument("--proto", default="fam")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--root", required=True)
    ap.add_argument("--onset", type=float, default=None)
    ap.add_argument("--out", default="arm_times.csv")
    ap.add_argument("--min-frac", dest="min_frac", type=float, default=0.5,
                    help="ti le seed toi thieu phai kich hoat thi moi tinh la "
                         "co kich hoat (mac dinh 0.5)")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    d = Data([a.npz])
    z = np.load(a.npz, allow_pickle=True)
    rid = [str(x) for x in z["rid"]]
    coh = [str(x) for x in z["coh"]] if "coh" in z.files else [""] * len(rid)
    print(f"npz: {d.N} run, nhom = {sorted(set(coh))}")

    arm, nseed = arm_times(d, a.dir, a.model, a.proto, a.budget, a.min_frac)
    if arm is None:
        return 1
    ny = int(sum(1 for i in arm if d.y[i] == 1))
    print(f"{a.model}/{a.proto} @ budget {a.budget}: {nseed} seed, "
          f"{len(arm)} run co kich hoat ({ny} ransomware, {len(arm)-ny} benign)")
    if arm:
        ts = np.array(list(arm.values()))
        print(f"thoi diem kich hoat: trung vi {np.median(ts):.1f}s  "
              f"khoang {ts.min():.1f}-{ts.max():.1f}s")

    idx = index_runs(os.path.expanduser(a.root))
    print(f"quet {a.root}: {len(idx)} ten run, "
          f"{sum(len(v) for v in idx.values())} thu muc co ata_write.csv")
    dup = sum(1 for v in idx.values() if len(v) > 1)
    if dup:
        print(f"  {dup} ten trung o nhieu noi -> chon theo nhom phan cung")

    hit, miss = {}, []
    for i, t in arm.items():
        paths = idx.get(rid[i])
        if not paths:
            miss.append(rid[i]); continue
        hit[pick(paths, coh[i])] = t
    print(f"ghep duoc {len(hit)}/{len(arm)}")
    if miss:
        print(f"  thieu thu muc cho {len(miss)} run, vi du: {miss[:3]}")
    for p, t in list(hit.items())[:3]:
        print(f"  vi du: {t:7.2f}s  {p}")

    if a.inspect:
        print("\n(--inspect: khong ghi file)")
        return 0
    if not hit:
        print("khong co gi de ghi"); return 1

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# run_dir", "arm_time", "onset"])
        for p, t in sorted(hit.items()):
            w.writerow([p, f"{t:.4f}",
                        "" if a.onset is None else f"{a.onset:.4f}"])
    print(f"\nghi {len(hit)} dong vao {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
