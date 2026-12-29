#!/usr/bin/env python3
"""
fam_test.py -- kiem dinh o CAP HO thay vi cap lan chay.

Van de: 60 lan chay ransomware chi den tu 6 ho. Mười lan chay cua cung mot ho
khong doc lap nhu muoi ho khac nhau, nen Wilcoxon tren n = 60 phong dai muc y
nghia. Co so mau doc lap thuc te la 6.

Script nay gop thiet hai theo ho truoc (trung binh trong tung ho), roi chay
kiem dinh hoan vi dau chinh xac tren 6 hieu so bat cap. Voi 6 ho, tong so hoan
vi la 2^6 = 64, nen gia tri p nho nhat co the dat duoc la 1/64 = 0.016. Day la
gioi han that cua du lieu, va bao cao no trung thuc hon la dua ra p = 1e-9.

USAGE
  python fam_test.py --dir results/batch2 --npz ransmap_ext3.npz \
      --proto fam --budget 0.05 --ref gbdt
"""

import argparse, collections, glob, itertools, os, re, sys
import numpy as np

from exp_all import Data, tix, dmg, pick_tau


def per_run_damage(d, path, budget):
    z = np.load(path, allow_pickle=True)
    RM, fold = z["RM"], z["fold"]
    peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
    tested = np.where(fold >= 0)[0]
    out = {}
    for k in sorted(set(fold[tested].tolist())):
        te = [i for i in tested if fold[i] == k]
        cal = np.array([i for i in tested if fold[i] != k], int)
        tau = pick_tau(d, RM, peak, cal, budget)
        if tau is None:
            continue
        for i in te:
            if d.y[i] == 1:
                out[i] = dmg(d, i, tix(RM, d.L, i, tau))
    return out


def by_family(d, runs):
    acc = collections.defaultdict(list)
    for i, v in runs.items():
        acc[d.fam[i]].append(v)
    return {f: float(np.mean(v)) for f, v in acc.items()}


def sign_perm_test(diff):
    """Exact two-sided sign-flip permutation test. diff = a - b per family."""
    diff = np.asarray([x for x in diff if x != 0.0], float)
    n = len(diff)
    if n == 0:
        return 1.0, 0.0, 0
    obs = diff.mean()
    stats = [np.mean(diff * np.array(s)) for s in itertools.product([1, -1], repeat=n)]
    stats = np.asarray(stats)
    p = float(np.mean(np.abs(stats) >= abs(obs) - 1e-12))
    return p, obs, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--proto", default="fam")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--ref", default="gbdt")
    a = ap.parse_args()

    d = Data([a.npz])
    models = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.dir, f"*_{a.proto}_seed*.npz"))):
        m = re.match(rf"(.+)_{a.proto}_seed(\d+)\.npz$", os.path.basename(f))
        if m:
            models[m.group(1)].append(f)
    if a.ref not in models:
        print(f"khong co mo hinh tham chieu '{a.ref}' trong {a.dir}")
        return 1

    fam_mean = {}
    for name, files in models.items():
        acc = collections.defaultdict(list)
        for f in files:
            for fam, v in by_family(d, per_run_damage(d, f, a.budget)).items():
                acc[fam].append(v)
        fam_mean[name] = {f: float(np.mean(v)) for f, v in acc.items()}

    fams = sorted(fam_mean[a.ref])
    print(f"giao thuc {a.proto}, ngan sach {a.budget}, tham chieu {a.ref}")
    print(f"so ho doc lap: {len(fams)}  ->  p nho nhat co the dat: "
          f"{1/2**len(fams):.3f}\n")

    hdr = f"{'mo hinh':14s} " + " ".join(f"{f[:8]:>9s}" for f in fams) + \
          f" {'TB ho':>8s} {'p (hoan vi)':>12s} {'thang':>6s}"
    print(hdr); print("-" * len(hdr))
    ref = fam_mean[a.ref]
    for name in sorted(fam_mean, key=lambda n: np.mean(list(fam_mean[n].values()))):
        fm = fam_mean[name]
        cells = " ".join(f"{fm.get(f, float('nan')):9.1f}" for f in fams)
        mean = np.mean([fm.get(f, np.nan) for f in fams])
        if name == a.ref:
            print(f"{name:14s} {cells} {mean:8.1f} {'(tham chieu)':>12s}")
            continue
        diff = [fm.get(f, np.nan) - ref.get(f, np.nan) for f in fams]
        diff = [x for x in diff if not np.isnan(x)]
        p, obs, n = sign_perm_test(diff)
        wins = sum(1 for x in diff if x > 0)
        print(f"{name:14s} {cells} {mean:8.1f} {p:12.3f} "
              f"{wins:3d}/{len(diff):<3d}")

    print("\n'thang' = so ho ma mo hinh tham chieu gay it thiet hai hon")
    print("p tinh bang hoan vi dau chinh xac tren trung binh theo ho,")
    print("khong phai tren tung lan chay -- tranh phong dai co mau.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
