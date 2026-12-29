#!/usr/bin/env python3
"""
check_all.py -- xac minh ransmap_all.npz co dung de dung lai chi muc 530 khong.

Bo canh: ransmap_ext3.npz bi ghi de va chi con 190 run (ba nhom celeron/mix da
bi xoa khoi dia tu truoc). File diem so trong results/batch2 lap chi muc theo
530 run nen hien khong dung duoc. ransmap_all.npz con du 530 dong.

De dung ransmap_all lam khung chi muc, phai dung CA BA dieu sau:

  1. D cua ransmap_all bang D cua ext3 tren 190 run i3 (cung mot dai luong)
  2. L va y cung khop tren 190 run do
  3. Mang fold trong file diem so khop voi cau truc nhom/ho cua ransmap_all

Dieu 3 la quan trong nhat: no chung minh THU TU DONG cua ransmap_all chinh la
thu tu ma cac mo hinh da duoc huan luyen, chu khong phai mot thu tu khac tinh
co cung do dai.

    python check_all.py
"""

import collections, glob, os, sys
import numpy as np

ALL = "ransmap_all.npz"
EXT = "ransmap_ext3.npz"
SCORE = "results/batch2"


def fam_of(app):
    return str(app).split("_")[0]


def main():
    if not (os.path.exists(ALL) and os.path.exists(EXT)):
        print("thieu file npz"); return 1
    a = np.load(ALL, encoding="bytes", allow_pickle=True)
    e = np.load(EXT, allow_pickle=True)

    ra = [str(v) for v in a["rid"]]
    re_ = [str(v) for v in e["rid"]]
    pos = {r: i for i, r in enumerate(ra)}
    common = [r for r in re_ if r in pos]
    print(f"ransmap_all : {len(ra)} run")
    print(f"ext3 moi    : {len(re_)} run")
    print(f"trung ten   : {len(common)} run\n")
    if len(common) < 150:
        print("QUA IT TEN TRUNG -- hai file dung quy uoc dat ten khac nhau.")
        return 1

    ia = np.array([pos[r] for r in common])
    ie = np.array([re_.index(r) for r in common])

    ok = True
    for k in ("y", "L"):
        same = np.array_equal(np.asarray(a[k])[ia], np.asarray(e[k])[ie])
        ok &= same
        print(f"  {k:3s} khop tren run chung : {same}")

    Da, De = np.asarray(a["D"]), np.asarray(e["D"])
    T = min(Da.shape[1], De.shape[1])
    d_same = np.allclose(Da[ia, :T], De[ie, :T], atol=1e-4)
    print(f"  D   khop tren run chung : {d_same}")
    if not d_same:
        diff = np.abs(Da[ia, :T] - De[ie, :T])
        print(f"      chenh lech lon nhat {diff.max():.4f}, "
              f"so o lech {int((diff > 1e-4).sum())}")
    ok &= d_same

    # --- check 3: do the folds in the score file match ransmap_all's structure? ---
    print()
    f = os.path.join(SCORE, "gbdt_fam_seed0.npz")
    if not os.path.exists(f):
        print("khong thay file diem so mau"); return 1
    s = np.load(f, allow_pickle=True)
    fold = s["fold"]
    print(f"  file diem so: {fold.shape[0]} dong  (ransmap_all: {len(ra)})")
    if fold.shape[0] != len(ra):
        print("  LECH DO DAI -- ransmap_all khong phai khung dung")
        return 1

    fam = np.array([fam_of(v) for v in a["app"]])
    y = np.asarray(a["y"])
    bad = 0
    print("\n  fold  ho ransomware trong tap test")
    for k in sorted(set(fold[fold >= 0].tolist())):
        te = np.where(fold == k)[0]
        fams = sorted(set(fam[te][y[te] == 1].tolist()))
        print(f"   {k:3d}   {fams}")
        if len(fams) != 1:
            bad += 1
    if bad:
        print(f"\n  {bad} fold co nhieu hon mot ho -- giao thuc fam phai tach ho,")
        print("  nen thu tu dong cua ransmap_all KHONG khop voi luc huan luyen.")
        ok = False
    else:
        print("\n  moi fold giu dung mot ho -> thu tu dong KHOP")

    print("\n" + ("DUNG DUOC -- co the dung ransmap_all lam khung chi muc 530"
                  if ok else
                  "UNUSABLE -- the dataset must be downloaded again"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
