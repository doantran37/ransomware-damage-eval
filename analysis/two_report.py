#!/usr/bin/env python3
"""two_report.py -- single-stage against two-stage comparison table."""
import argparse, csv, glob, os
import numpy as np

FAM = ("conti", "revil", "ryuk", "wannacry", "lockbit", "darkside")
isran = lambda p: p.lower().startswith(FAM)

LAB = {
    "none":        "Khong bao ve",
    "single_kill": "Mot tang: dung tien trinh @ 5%",
    "two_a":       "Hai tang: snap@10% + dung@1%",
    "two_b":       "Hai tang: snap@20% + dung@1%",
    "two_c":       "Hai tang: snap@10% + dung@2%",
    "cont":        "CoW lien tuc (khong can phat hien)",
}
ORDER = ["none", "single_kill", "two_a", "two_c", "two_b", "cont"]


def load(path):
    out = []
    for r in csv.DictReader(open(path, newline="")):
        try:
            out.append(dict(
                prog=r["program"], perm=float(r["perm_MB"]),
                peak=float(r["peak_MB"]), total=float(r["total_MB"]),
                armed=int(r["armed"] or 0), killed=int(r.get("killed") or 0),
                gap=float(r["gap_s"]) if r.get("gap_s") else None))
        except (KeyError, ValueError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/two")
    a = ap.parse_args()
    D = {}
    for f in glob.glob(os.path.join(a.dir, "*.csv")):
        t = os.path.splitext(os.path.basename(f))[0]
        if t.startswith("pair_"):
            continue
        rows = load(f)
        if rows:
            D[t] = rows
    if not D:
        print(f"khong co ket qua trong {a.dir}"); return 1

    h = (f"{'cau hinh':36s} {'nR':>4s} {'mat TB':>8s} {'mat TV':>8s} "
         f"{'dia':>8s} | {'nB':>3s} {'snap%':>6s} {'DUNG NHAM%':>11s} "
         f"{'dia_lanh':>9s}")
    print(h); print("-" * len(h))
    base = None
    for t in [x for x in ORDER if x in D] + [x for x in sorted(D) if x not in ORDER]:
        R = [r for r in D[t] if isran(r["prog"])]
        B = [r for r in D[t] if not isran(r["prog"])]
        m = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else float("nan")
        md = lambda xs, k: float(np.median([x[k] for x in xs])) if xs else float("nan")
        snap_r = m(R, "armed")
        kill_b = m(B, "killed")
        if t == "none":
            base = m(R, "perm")
        warn = "  <-- THIEU RUN" if len(R) + len(B) < 190 else ""
        print(f"{LAB.get(t, t):36s} {len(R):4d} {m(R,'perm'):8.1f} "
              f"{md(R,'perm'):8.1f} {m(R,'peak'):8.1f} | {len(B):3d} "
              f"{snap_r:5.0%} {kill_b:10.1%} {m(B,'peak'):9.1f}{warn}")
        gaps = [r["gap"] for r in R if r["gap"] is not None]
        if gaps:
            print(f"{'':36s}   khoang cach hai tang: trung vi "
                  f"{np.median(gaps):.1f}s, dung {m(R,'killed'):.0%} so run ransomware")

    print()
    print("nR / nB    = so run ransomware / lanh tinh (day du la 130 / 60)")
    print("mat TB/TV  = MB mat vinh vien tren run ransomware")
    print("dia        = MB ban sao dinh diem tren run ransomware")
    print("snap%      = ti le run ransomware duoc bat snapshot")
    print("DUNG NHAM% = ti le run LANH TINH bi dung tien trinh -- loi dat nhat")
    print("dia_lanh   = MB ban sao tren run lanh tinh")
    if base:
        print(f"\nso voi khong bao ve ({base:.1f} MB):")
        for t in [x for x in ORDER if x in D]:
            if t == "none":
                continue
            R = [r for r in D[t] if isran(r["prog"])]
            p = float(np.mean([x["perm"] for x in R])) if R else float("nan")
            print(f"  {LAB.get(t,t):36s} cuu {100*(1-p/base):5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
