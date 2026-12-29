#!/usr/bin/env python3
"""
patch_famonly.py -- them giao thuc 'famonly' vao exp_all.py.

Giao thuc 'fam' hien bo ra MOT ho ransomware VA MOT chuong trinh lanh tinh cung
luc, nen khong biet ket qua xau la do ho la hay do chuong trinh lanh tinh la.

'famonly' giu nguyen phan ransomware (ho bi giu lai hoan toan) nhung moi chuong
trinh lanh tinh deu da xuat hien trong huan luyen -- chi khac lan chay. Hieu so
giua hai giao thuc chinh la phan dong gop cua dich chuyen chuong trinh lanh tinh.

  python patch_famonly.py            # va tai cho, tu sao luu .bak
"""
import re, shutil, sys, os

P = "exp_all.py"
if not os.path.exists(P):
    sys.exit(f"khong thay {P} -- chay trong thu muc du an")

s = open(P, encoding="utf8").read()
if "famonly" in s:
    print("exp_all.py da co 'famonly', khong lam gi")
    sys.exit(0)

anchor = '''    elif protocol == "hw":'''
if anchor not in s:
    sys.exit("khong tim thay diem chen -- exp_all.py da bi sua khac di")

NEW = '''    elif protocol == "famonly":
        # Only the ransomware family is unseen. Every benign program appears in
        # training; only a subset of their RUNS is held out to measure false alarms.
        # Comparing with 'fam' separates family shift from program shift
        # trinh lanh tinh.
        rng = np.random.default_rng(1000 + seed)
        ben = np.array([i for i in OI if d.y[i] == 0], int)
        rng.shuffle(ben)
        hold = set(ben[:max(1, int(round(0.3 * len(ben))))].tolist())
        for k in range(6):
            te = np.array(sorted([i for i in OI if d.app[i] == RAN[k]]
                                 + sorted(hold)), int)
            tr = np.array([i for i in OI
                           if d.app[i] != RAN[k] and i not in hold], int)
            if len(te) and len(tr):
                folds.append((f"famonly{k}:{RAN[k]}", tr, te))

'''
s = s.replace(anchor, NEW + anchor, 1)
s = s.replace('for proto in ["fam", "famvar", "hw", "hwonly", "rand", "mix"]:',
              'for proto in ["fam", "famonly", "famvar", "hw", "hwonly", '
              '"rand", "mix"]:')
s = s.replace("  * protocols in one place: fam / famvar / hw / hwonly / rand / mix",
              "  * protocols in one place: fam / famonly / famvar / hw / hwonly "
              "/ rand / mix")

shutil.copy(P, P + ".bak")
open(P, "w", encoding="utf8").write(s)
print(f"da va {P} (ban cu luu o {P}.bak)")
print("chay 'python exp_all.py --selftest' de kiem tra khong ro ri du lieu")
