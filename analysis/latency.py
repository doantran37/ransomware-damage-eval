#!/usr/bin/env python3
"""
latency.py -- bang bo sung cho Bang 5: thoi diem vuot nguong va thiet hai
theo byte, de chung minh TRUC TIEP rang chuyen nen tang lam nguong bi vuot
MUON HON chu khong phai lam ransomware ghi nhanh hon.

Thiet hai xap xi bang (toc do ghi) x (thoi gian den khi phat hien). Bai dang
khang dinh ve so hang thu hai nhung chua bao gio do no. Script nay do ca hai:

    do tre vuot nguong   = chi so cua so dau tien vuot tau, nhan 0,5 s
    E (lenh ghi)         = cumsum(D)  x 4096        -- thuoc do cu
    E (byte)             = cumsum(Db)               -- can npz da va
    toc do ghi           = cumsum(Ds) / thoi luong  -- can npz da va
    lenh tren MB         = cumsum(Dn) / cumsum(Ds)  -- KIEM TRA BIEN GAY NHIEU

Cot cuoi la cot quan trong nhat. Neu i3 va Celeron cho cung so lenh tren moi
megabyte thi viec dem theo lenh khong gay sai lech, va he so 12 lan la that.
Neu khac nhau dang ke thi phai bo thuoc do theo lenh.

USAGE
  python latency.py --dir results/batch2 --npz ransmap_ext3.npz \
      --model gbdt --proto fam --budget 0.05
  python latency.py --proto hw     --budget 0.05
  python latency.py --proto hwonly --budget 0.05
"""

import argparse, collections, glob, os, sys
import numpy as np

from exp_all import Data, tix, pick_tau

WIN = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--model", default="gbdt")
    ap.add_argument("--proto", default="fam")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--exclude-rid", dest="excl", default=None)
    a = ap.parse_args()

    d = Data([a.npz])
    z = np.load(a.npz, allow_pickle=True)
    has = {k: (k in z.files) for k in ("Db", "Dn", "Ds")}
    CUM = {k: np.cumsum(z[k], 1) for k in has if has[k]}
    rid = [str(v) for v in z["rid"]]
    skip = {i for i, r in enumerate(rid) if a.excl and a.excl in r}

    files = sorted(glob.glob(os.path.join(a.dir,
                                          f"{a.model}_{a.proto}_seed*.npz")))
    if not files:
        print(f"khong co {a.model}_{a.proto}_seed*.npz trong {a.dir}")
        return 1

    acc = collections.defaultdict(list)
    ndet = ntot = 0
    for f in files:
        y = np.load(f, allow_pickle=True)
        RM, fold = y["RM"], y["fold"]
        peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
        tested = [i for i in np.where(fold >= 0)[0] if i not in skip]
        for k in sorted(set(fold[tested].tolist())):
            te = [i for i in tested if fold[i] == k]
            cal = np.array([i for i in tested if fold[i] != k], int)
            tau = pick_tau(d, RM, peak, cal, a.budget)
            if tau is None:
                continue
            for i in te:
                if d.y[i] != 1:
                    continue
                ntot += 1
                j = tix(RM, d.L, i, tau)
                last = max(int(d.L[i]) - 1, 0)
                dur = (last + 1) * WIN
                end = j if j >= 0 else last
                if j >= 0:
                    ndet += 1
                    acc["lat"].append(j * WIN)
                acc["E_ops"].append(float(d.CUMD[i, end]) * 4096 / 1e6)
                if "Db" in CUM:
                    acc["E_byte"].append(float(CUM["Db"][i, end]) / 1e6)
                if "Ds" in CUM:
                    tot = float(CUM["Ds"][i, last])
                    acc["rate"].append(tot / 1e6 / max(dur, 1e-9))
                    if "Dn" in CUM:
                        nops = float(CUM["Dn"][i, last])
                        acc["ops_per_MB"].append(nops / max(tot / 1e6, 1e-9))

    m = lambda k: (float(np.mean(acc[k])) if acc[k] else float("nan"))
    sd = lambda k: (float(np.std(acc[k])) if acc[k] else float("nan"))
    print(f"\n{a.model} / {a.proto} / b={a.budget}  "
          f"({len(files)} seed, {ntot} lan cham run ransomware)")
    if skip:
        print(f"  da loai {len(skip)} run khop '{a.excl}'")
    print(f"  ti le phat hien            {ndet}/{ntot} = {ndet/max(ntot,1):.3f}")
    print(f"  DO TRE VUOT NGUONG         {m('lat'):8.2f} s   (do lech {sd('lat'):.2f})")
    print(f"  E theo lenh ghi            {m('E_ops'):8.1f} MB")
    if "E_byte" in acc and acc["E_byte"]:
        print(f"  E THEO BYTE THAT           {m('E_byte'):8.1f} MB")
    else:
        print("  E theo byte that           -- npz chua co 'Db', chay patch_bytes.py")
    if acc.get("rate"):
        print(f"  toc do ghi                 {m('rate'):8.2f} MB/s")
    if acc.get("ops_per_MB"):
        print(f"  LENH GHI TREN MOI MB       {m('ops_per_MB'):8.1f}   "
              f"<-- so sanh giua cac giao thuc")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
