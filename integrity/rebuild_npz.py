#!/usr/bin/env python3
"""
rebuild_npz.py -- dung lai ransmap_ext3.npz voi du 530 dong.

Boi canh. Ba nhom cel-2133, cel-1600, mix da bi xoa khoi dia tu truoc. Lan
trich xuat vua roi vi the chi ra 190 run va ghi de mat ban 530 dong, khien moi
file diem so trong results/batch2 (lap chi muc theo 530) khong dung duoc nua.

check_all.py da xac minh ransmap_all.npz con du 530 dong, va thu tu dong cua
no dung bang thu tu luc huan luyen -- bang chung: moi fold cua giao thuc fam
chua dung mot ho ransomware.

Script nay ghep:
    khung 530 dong  <- ransmap_all.npz  (rid, app, coh, y, L, D, X)
    Db, Dn, Ds      <- ransmap_ext3.npz (chi 190 run i3 con trace)
                       cac dong con lai de NaN

NaN chu khong phai 0, de bat ky phep tinh nao cham vao chung se ra NaN va lo
ra ngay, thay vi lang le bao cao mot con so thap hon su that.

CANH BAO. File ket qua dung cho PHAN TICH LAI tu diem so da luu. Khong dung de
huan luyen: cot X lay tu ransmap_all nen khong phai bo dac trung ext3.

    python rebuild_npz.py            # xem truoc, khong ghi
    python rebuild_npz.py --write    # ghi that
"""

import argparse, os, shutil, sys
import numpy as np

ALL = "ransmap_all.npz"
EXT = "ransmap_ext3.npz"
KEEP = "ransmap_ext3_i3only.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    A = np.load(ALL, encoding="bytes", allow_pickle=True)
    E = np.load(EXT, allow_pickle=True)

    ra = [str(v) for v in A["rid"]]
    re_ = [str(v) for v in E["rid"]]
    N, T = np.asarray(A["D"]).shape
    pos = {r: i for i, r in enumerate(ra)}
    print(f"khung       : {N} dong, T = {T}")
    print(f"co byte     : {len(re_)} run i3")

    out = {}
    for k in A.files:
        out[k] = A[k]

    for name in ("Db", "Dn", "Ds"):
        if name not in E.files:
            print(f"CANH BAO: {EXT} khong co '{name}', bo qua")
            continue
        src = np.asarray(E[name], dtype=np.float32)
        dst = np.full((N, T), np.nan, dtype=np.float32)
        hit = 0
        for j, r in enumerate(re_):
            i = pos.get(r)
            if i is None:
                continue
            t = min(T, src.shape[1])
            dst[i, :t] = src[j, :t]
            if t < T:
                dst[i, t:] = 0.0          # phan dem ngoai do dai that
            hit += 1
        out[name] = dst
        print(f"  {name}: dien {hit} dong, {N - hit} dong de NaN")

    mask = np.zeros(N, dtype=bool)
    for r in re_:
        if r in pos:
            mask[pos[r]] = True
    out["has_bytes"] = mask
    print(f"  has_bytes: {int(mask.sum())} True / {N}")

    # verify before writing
    assert len(out["rid"]) == N
    assert np.asarray(out["D"]).shape == (N, T)
    for name in ("Db", "Dn", "Ds"):
        if name in out:
            assert out[name].shape == (N, T), name
            assert np.isfinite(out[name][mask]).all(), f"{name} co NaN o dong co trace"

    if not a.write:
        print("\n(xem truoc -- chua ghi gi. Them --write de ghi that)")
        return 0

    if not os.path.exists(KEEP):
        shutil.copy(EXT, KEEP)
        print(f"\nban 190 dong giu lai o {KEEP}")
    np.savez_compressed(EXT, **out)
    print(f"ghi {EXT}: {N} dong")
    print("\nKIEM LAI NGAY bang mot con so da biet:")
    print("  python3 latency2.py --ref hwonly --tgt hw "
          "--exclude-rid LockBit-20221006_16-38-01")
    print("  phai ra do tre 20.99 / 44.90 s va E 13.5 / 162.4 MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
