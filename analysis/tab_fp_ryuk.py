#!/usr/bin/env python3
"""
tab_fp_ryuk.py -- hai bang nho lay tu du lieu da co, khong train lai.

(A) Phan ra bao dong gia theo chuong trinh lanh tinh.
    Tra loi R2-1: mot allowlist gom vai chuong trinh xoa duoc bao nhieu phan tram
    bao dong nham? Neu 90% bao nham den tu 2-3 chuong trinh thi telemetry tang
    tren la giai phap re; neu trai deu thi khong.

(B) Dac trung cua Ryuk so voi benign, cho mo hinh cua so va mo hinh chuoi.
    Tra loi vi sao GBDT/MLP/RF bat duoc Ryuk 100% con CNN 0%.

USAGE
  python tab_fp_ryuk.py --dir results/batch2 --npz ransmap_ext3.npz \
      --models gbdt mlp rf cnn transformer --proto fam --budget 0.05
"""

import argparse, collections, glob, os, re, sys
import numpy as np

from exp_all import Data, tix, pick_tau

WIN = 0.5


def fp_breakdown(d, score_dir, models, proto, budget):
    """False alarms per program, pooled over seeds."""
    print("=" * 74)
    print("(A) BAO DONG GIA THEO CHUONG TRINH LANH TINH")
    print("=" * 74)
    apps = np.array([str(x) for x in d.app]) if hasattr(d, "app") else None
    for model in models:
        files = sorted(glob.glob(os.path.join(score_dir,
                                              f"{model}_{proto}_seed*.npz")))
        if not files:
            continue
        hit = collections.Counter()
        tot = collections.Counter()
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
                    if d.y[i] == 1:
                        continue
                    a = apps[i] if apps is not None else "?"
                    tot[a] += 1
                    if tix(RM, d.L, i, tau) >= 0:
                        hit[a] += 1
        if not tot:
            continue
        n_fp = sum(hit.values())
        print(f"\n{model}  (tong {n_fp} bao nham / {sum(tot.values())} luot benign)")
        print(f"  {'chuong trinh':14s} {'bao nham':>9s} {'luot':>6s} {'ti le':>7s} "
              f"{'% tong bao nham':>16s}")
        cum = 0
        for a, c in hit.most_common():
            cum += c
            print(f"  {a:14s} {c:9d} {tot[a]:6d} {c/tot[a]:7.1%} "
                  f"{c/n_fp:15.1%}  (luy ke {cum/n_fp:.0%})")
        for a in sorted(set(tot) - set(hit)):
            print(f"  {a:14s} {0:9d} {tot[a]:6d} {0.0:7.1%} {0.0:15.1%}")


def ryuk_features(d, npz_path, cols=24):
    """Compare Ryuk features against benign, over active windows only."""
    print("\n" + "=" * 74)
    print("(B) DAC TRUNG RYUK SO VOI BENIGN")
    print("=" * 74)
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"]                      # (N, T, F)
    app = np.array([str(x) for x in z["app"]])
    grp = np.array([str(x) for x in z["grp"]]) if "grp" in z.files else app
    y = z["y"]
    L = z["L"]

    def stack(mask):
        out = []
        for i in np.where(mask)[0]:
            out.append(X[i, :int(L[i]), :cols])
        return np.concatenate(out, 0) if out else np.zeros((0, cols))

    is_ryuk = np.array([g.lower().startswith("ryuk") for g in grp])
    is_ben = y == 0
    R = stack(is_ryuk)
    B = stack(is_ben)
    if not len(R) or not len(B):
        print("khong du du lieu"); return
    print(f"Ryuk: {int(is_ryuk.sum())} run, {len(R)} cua so | "
          f"benign: {int(is_ben.sum())} run, {len(B)} cua so\n")

    mr, sr = R.mean(0), R.std(0)
    mb, sb = B.mean(0), B.std(0)
    pooled = np.sqrt((sr ** 2 + sb ** 2) / 2) + 1e-9
    dz = (mr - mb) / pooled
    order = np.argsort(-np.abs(dz))

    print(f"  {'cot':>4s} {'Ryuk TB':>12s} {'benign TB':>12s} {'Cohen d':>9s}")
    for j in order[:10]:
        star = "  <- cross-stream" if j in (22, 23) else ""
        print(f"  {j:4d} {mr[j]:12.4f} {mb[j]:12.4f} {dz[j]:+9.2f}{star}")

    print("\n  hai dac trung cross-stream (bat buoc bao cao):")
    for j in (22, 23):
        print(f"    cot {j}: Ryuk {mr[j]:.4f} vs benign {mb[j]:.4f}  "
              f"(d = {dz[j]:+.2f})")

    # peak of the raw score: the per-window model sees one window at a time,
    # so what matters is whether ANY window far exceeds benign
    print("\n  phan vi cua cot 22 (X1):")
    for q in (50, 90, 99, 100):
        print(f"    p{q:<3d}  Ryuk {np.percentile(R[:, 22], q):.4f}   "
              f"benign {np.percentile(B[:, 22], q):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--models", nargs="+",
                    default=["gbdt", "mlp", "rf", "cnn", "transformer"])
    ap.add_argument("--proto", default="fam")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--cols", type=int, default=24)
    ap.add_argument("--skip-fp", action="store_true")
    ap.add_argument("--skip-ryuk", action="store_true")
    a = ap.parse_args()

    d = Data([a.npz])
    if not a.skip_fp:
        fp_breakdown(d, a.dir, a.models, a.proto, a.budget)
    if not a.skip_ryuk:
        ryuk_features(d, a.npz, a.cols)
    return 0


if __name__ == "__main__":
    sys.exit(main())
