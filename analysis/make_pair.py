#!/usr/bin/env python3
"""
make_pair.py -- sinh cap nguong tau_1 < tau_2 cho phan ung hai tang.

tau_1 (snapshot): chon o ngan sach LONG, vi bao dong nham chi ton dung luong.
tau_2 (dung tien trinh): chon o ngan sach CHAT, vi dung nham la mat kha dung.

Xuat CSV bon cot ma snap_sim2.py doc duoc:
    run_dir, arm_time, onset, kill_time

Cot arm_time rong = khong bao gio bat snapshot; kill_time rong = khong bao gio
dung tien trinh. Ca hai deu la truong hop hop le.

USAGE
  python make_pair.py --dir results/batch2 --npz ransmap_ext3.npz \
      --model gbdt --proto famvar --b1 0.10 --b2 0.01 \
      --root ~/doan_ransomware/ransmap/dataset --out pair_10_01.csv
"""

import argparse, csv, glob, os, sys
from collections import defaultdict

import numpy as np

from exp_all import Data, tix, pick_tau

WIN = 0.5

COH_HINT = {
    "orig-i3":  ["i3"],
    "cel-2133": ["celeron", "2133"],
    "cel-1600": ["celeron", "1600"],
}


def crossing_times(d, score_dir, model, proto, budget, min_frac=0.5):
    """{chi so run: thoi diem vuot nguong (giay)} o mot muc ngan sach."""
    files = sorted(glob.glob(os.path.join(score_dir,
                                          f"{model}_{proto}_seed*.npz")))
    if not files:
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
    return out, len(files)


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
        s = sum(1 for h in hints if h in p.lower())
        if s > score:
            best, score = p, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--model", default="gbdt")
    ap.add_argument("--proto", default="famvar")
    ap.add_argument("--b1", type=float, default=0.10,
                    help="ngan sach cho tau_1 (snapshot) -- long")
    ap.add_argument("--b2", type=float, default=0.01,
                    help="ngan sach cho tau_2 (dung tien trinh) -- chat")
    ap.add_argument("--root", required=True)
    ap.add_argument("--onset", type=float, default=None)
    ap.add_argument("--min-frac", dest="min_frac", type=float, default=0.5)
    ap.add_argument("--out", default="pair.csv")
    a = ap.parse_args()

    if a.b1 < a.b2:
        print(f"CANH BAO: b1={a.b1} nho hon b2={a.b2}. Hai tang chi co y nghia "
              f"khi tau_1 de vuot hon tau_2, tuc b1 > b2.")

    d = Data([a.npz])
    z = np.load(a.npz, allow_pickle=True)
    rid = [str(v) for v in z["rid"]]
    coh = [str(v) for v in z["coh"]] if "coh" in z.files else [""] * len(rid)

    t1, n1 = crossing_times(d, a.dir, a.model, a.proto, a.b1, a.min_frac)
    t2, n2 = crossing_times(d, a.dir, a.model, a.proto, a.b2, a.min_frac)
    if t1 is None or t2 is None:
        print("khong co file diem so"); return 1

    def split(t):
        r = sum(1 for i in t if d.y[i] == 1)
        return r, len(t) - r

    r1, b1n = split(t1)
    r2, b2n = split(t2)
    print(f"{a.model}/{a.proto}, {n1} seed")
    print(f"  tau_1 @ b={a.b1}: {len(t1)} run vuot ({r1} ransomware, {b1n} benign)")
    print(f"  tau_2 @ b={a.b2}: {len(t2)} run vuot ({r2} ransomware, {b2n} benign)")

    # kiem tra thu tu: tau_1 phai vuot truoc tau_2
    both = [i for i in t1 if i in t2]
    bad = [i for i in both if t2[i] < t1[i] - 1e-9]
    print(f"  {len(both)} run vuot ca hai nguong; {len(bad)} run co tau_2 truoc "
          f"tau_1 (se dung max de giu thu tu)")
    if both:
        gaps = np.array([t2[i] - t1[i] for i in both if t2[i] >= t1[i]])
        if len(gaps):
            print(f"  khoang cach hai tang: trung vi {np.median(gaps):.1f}s, "
                  f"khoang {gaps.min():.1f}-{gaps.max():.1f}s")

    idx = index_runs(os.path.expanduser(a.root))
    print(f"  quet {a.root}: {len(idx)} ten run")

    rows, miss = [], 0
    for i in set(t1) | set(t2):
        paths = idx.get(rid[i])
        if not paths:
            miss += 1; continue
        p = pick(paths, coh[i])
        a1 = t1.get(i)
        a2 = t2.get(i)
        if a1 is not None and a2 is not None:
            a2 = max(a1, a2)               # tau_2 khong the som hon tau_1
        rows.append((p, a1, a2))
    print(f"  ghep duoc {len(rows)}, thieu thu muc cho {miss}")

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# run_dir", "arm_time", "onset", "kill_time"])
        for p, a1, a2 in sorted(rows):
            w.writerow([p,
                        "" if a1 is None else f"{a1:.4f}",
                        "" if a.onset is None else f"{a.onset:.4f}",
                        "" if a2 is None else f"{a2:.4f}"])
    print(f"\nghi {len(rows)} dong vao {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
