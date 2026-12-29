#!/usr/bin/env python3
"""
sweep_tau.py -- bien Pareto VET CAN cho chinh sach MOT nguong.

Thay vi chi thu nam muc ngan sach, script nay quet MOI nguong co the phan biet
duoc tu chinh cac diem so da luu. Ly do: giua hai gia tri dinh (peak) lien tiep
cua run benign, ha nguong khong lam thay doi so run benign bi dung, nen bien
Pareto chi co the gap khuc TAI cac gia tri do. Quet het chung la quet het bien.

Manh hon nua: nguong o day duoc chon khi DA BIET tap kiem thu (oracle). Neu cac
diem hai nguong van nam duoi duong cong nay thi ket luan khong con phu thuoc
vao viec chon ngan sach nao -- khong mot nguong don nao, ke ca nguong chon
hoan hao, dat toi duoc.

Nguong duoc chon RIENG cho tung fold, tu chinh cac run benign cua fold do.
Khong gop diem so giua cac fold, vi cac fold do cac mo hinh khac nhau sinh ra
va thang do khong dam bao so sanh duoc.

USAGE
  python sweep_tau.py --dir results/batch2 --npz ransmap_ext3.npz \
      --model gbdt --proto famvar --out results/sweep_famvar.csv
"""

import argparse, collections, csv, glob, os, re, sys
import numpy as np

from exp_all import Data, tix, dmg


def frontier_one(d, path):
    """[(so benign vuot, ti le benign vuot, thiet hai TB ransomware)] cho 1 seed."""
    z = np.load(path, allow_pickle=True)
    RM, fold = z["RM"], z["fold"]
    peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
    tested = np.where(fold >= 0)[0]

    # gom theo fold: moi fold co nguong rieng
    folds = sorted(set(fold[tested].tolist()))
    per_frac = collections.defaultdict(list)   # ti le benign -> [thiet hai run]
    n_ben_tot = n_ran_tot = 0

    for k in folds:
        te = [i for i in tested if fold[i] == k]
        ben = [i for i in te if d.y[i] == 0]
        ran = [i for i in te if d.y[i] == 1]
        if not ran:
            continue
        n_ben_tot += len(ben); n_ran_tot += len(ran)

        # ung vien nguong: ngay duoi tung dinh benign, cong nguong cao nhat
        pb = np.sort(np.array([peak[i] for i in ben], float))[::-1] if ben else \
             np.array([], float)
        eps = 1e-12
        cands = [(0, float(pb[0]) + eps if len(pb) else np.inf)]
        for m in range(1, len(pb) + 1):
            cands.append((m, float(pb[m - 1]) - eps))   # dung m run benign

        for m, tau in cands:
            frac = m / len(ben) if ben else 0.0
            for i in ran:
                per_frac[round(frac, 6)].append(dmg(d, i, tix(RM, d.L, i, tau)))

    return per_frac, n_ben_tot, n_ran_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--model", default="gbdt")
    ap.add_argument("--proto", default="famvar")
    ap.add_argument("--out", default="sweep.csv")
    a = ap.parse_args()

    d = Data([a.npz])
    files = sorted(glob.glob(os.path.join(a.dir,
                                          f"{a.model}_{a.proto}_seed*.npz")))
    if not files:
        print(f"khong co file diem so {a.model}_{a.proto}_seed*.npz trong {a.dir}")
        return 1

    acc = collections.defaultdict(list)
    nb = nr = 0
    for f in files:
        pf, b, r = frontier_one(d, f)
        nb, nr = b, r
        for frac, vals in pf.items():
            acc[frac].append(float(np.mean(vals)))

    rows = sorted((frac, float(np.mean(v)), float(np.std(v)))
                  for frac, v in acc.items())

    # drop dominated points: keep only the true Pareto frontier
    front, best = [], np.inf
    for frac, mb, sd in rows:
        if mb < best - 1e-9:
            front.append((frac, mb, sd)); best = mb

    print(f"{a.model}/{a.proto}, {len(files)} seed, "
          f"{nr} run ransomware / {nb} run benign moi seed")
    print(f"{len(rows)} nguong phan biet duoc, {len(front)} diem tren bien\n")
    print(f"{'benign dung':>12s} {'thiet hai TB':>13s} {'do lech':>9s}")
    print("-" * 38)
    for frac, mb, sd in front:
        print(f"{frac:11.1%} {mb:13.1f} {sd:9.1f}")

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["benign_frac", "damage_mean_MB", "damage_sd_MB", "on_frontier"])
        fr = {f for f, _, _ in front}
        for frac, mb, sd in rows:
            w.writerow([f"{frac:.6f}", f"{mb:.3f}", f"{sd:.3f}",
                        1 if frac in fr else 0])
    print(f"\nghi {len(rows)} dong vao {a.out}")

    # compare against the three two-threshold points
    print("\nDoi chieu ba diem hai nguong (thiet hai MB, ti le dung nham):")
    for lab, mb, ft in (("t1@10 t2@1", 45.7, 0.000),
                        ("t1@10 t2@2", 45.7, 0.033),
                        ("t1@20 t2@1", 39.4, 0.000)):
        dom = [(f, m) for f, m, _ in front if m <= mb + 1e-9 and f <= ft + 1e-9]
        print(f"  {lab:12s} ({mb:6.1f} MB, {ft:5.1%}) -> "
              f"{'KHONG nguong don nao dat duoc' if not dom else dom[:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
