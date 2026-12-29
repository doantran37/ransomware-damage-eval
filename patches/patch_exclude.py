#!/usr/bin/env python3
"""
patch_exclude.py -- them tuy chon --exclude-rid vao analyze_all.py.

Ly do: run LockBit-20221006_16-38-01 (nhom cel-2133) khong co trace doc, nen
ca sau dac trung doc lan hai dac trung cross-stream deu bang 0. Do la loi thu
thap du lieu, khong phai dac tinh cua ma doc. Giu lai thi moi mo hinh bi phat
vi mot khiem khuyet cua bo du lieu: rieng run nay them 16-18 MB vao trung binh
cua giao thuc hw va hwonly.

  python patch_exclude.py
  python analyze_all.py --dir results/batch2 --npz ransmap_ext3.npz \
      --budget 0.05 --ref gbdt --protocol hw --per-family \
      --exclude-rid LockBit-20221006_16-38-01
"""
import os, shutil, sys

P = "analyze_all.py"
if not os.path.exists(P):
    sys.exit(f"khong thay {P}")
s = open(P, encoding="utf8").read()
if "exclude_rid" in s:
    print("da co --exclude-rid, khong lam gi"); sys.exit(0)

# 1. filter inside analyse(): drop excluded runs from every computation
old = """def analyse(a):
    d = Data([a.npz])"""
new = """def analyse(a):
    d = Data([a.npz])
    drop = set()
    if getattr(a, "exclude_rid", None):
        want = set(a.exclude_rid)
        rid = [str(v) for v in np.load(a.npz, allow_pickle=True)["rid"]]
        drop = {i for i, r in enumerate(rid) if r in want}
        miss = want - {rid[i] for i in drop}
        print(f"loai {len(drop)} run: {sorted(rid[i] for i in drop)}")
        if miss:
            print(f"WARNING: rid not found {sorted(miss)}")"""
if old not in s:
    sys.exit("khong tim thay diem chen trong analyse()")
s = s.replace(old, new, 1)

# 2. ap dung bo loc sau khi tinh per_run
old2 = """        dmg_i, hit_i, fp_i, peak, tested = per_run(d, RM, fold, a.budget, tau_ext)
        key = (proto, model)"""
new2 = """        dmg_i, hit_i, fp_i, peak, tested = per_run(d, RM, fold, a.budget, tau_ext)
        if drop:
            dmg_i = {k: v for k, v in dmg_i.items() if k not in drop}
            hit_i = {k: v for k, v in hit_i.items() if k not in drop}
            fp_i = {k: v for k, v in fp_i.items() if k not in drop}
            tested = np.array([i for i in tested if i not in drop], int)
        key = (proto, model)"""
if old2 not in s:
    sys.exit("khong tim thay diem chen sau per_run()")
s = s.replace(old2, new2, 1)

# 3. tham so dong lenh
old3 = '''    ap.add_argument("--selftest", action="store_true")'''
new3 = '''    ap.add_argument("--exclude-rid", dest="exclude_rid", nargs="+", default=None,
                    help="ten run can loai khoi moi phan tich")
    ap.add_argument("--selftest", action="store_true")'''
s = s.replace(old3, new3, 1)

shutil.copy(P, P + ".bak")
open(P, "w", encoding="utf8").write(s)
print(f"da va {P} (ban cu: {P}.bak)")
