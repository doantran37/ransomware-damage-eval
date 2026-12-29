#!/usr/bin/env python3
"""
latency2.py -- tach bach HAI nguyen nhan lam thiet hai tang khi chuyen nen tang.

Thiet hai ~ (toc do ghi) x (thoi gian den khi phat hien). Do do rieng tung so
hang chua du: phai biet so hang nao chiu trach nhiem.

Phep PHAN THUC: voi chinh cac run cua giao thuc dich (vi du hw), tinh E tai
MOT MOC THOI GIAN CO DINH lay tu giao thuc goc (vi du do tre trung binh cua
fam), roi so voi E tai thoi diem vuot nguong THAT. Chenh lech giua hai con so
do CHI do viec vuot muon hon gay ra, vi cung mot tap run, cung mot trace.

    E_goc        E cua giao thuc goc tai thoi diem vuot that
    E_moc        E cua giao thuc dich tai moc thoi gian cua giao thuc goc
    E_that       E cua giao thuc dich tai thoi diem vuot that

    E_moc / E_goc    = phan do BAN THAN CAC RUN ghi nhieu hon
    E_that / E_moc   = phan do VUOT NGUONG MUON HON

Hai ti so nay nhan voi nhau ra tong he so. Neu ti so thu hai chiem phan lon
thi lap luan "nguong bi vuot muon" duoc chung minh truc tiep.

Script cung xu ly dung cac giao thuc MOT PHAN HOACH (rand, hwonly, mix): chung
khong co fold nao de hieu chuan nen muon tau tu fam cung mo hinh cung seed,
dung nhu Muc 3.5 mo ta.

USAGE
  python latency2.py --model gbdt --ref fam --tgt hw --budget 0.05 \
      --exclude-rid LockBit-20221006_16-38-01
  python latency2.py --tgt hwonly
"""

import argparse, collections, glob, os, re, sys
import numpy as np

from exp_all import Data, tix, pick_tau

WIN = 0.5
SINGLE = ("rand", "hwonly", "mix")       # giao thuc mot phan hoach


def load(dirn, model, proto, seed):
    f = os.path.join(dirn, f"{model}_{proto}_seed{seed}.npz")
    return np.load(f, allow_pickle=True) if os.path.exists(f) else None


def seeds_of(dirn, model, proto):
    out = []
    for f in glob.glob(os.path.join(dirn, f"{model}_{proto}_seed*.npz")):
        m = re.search(r"seed(\d+)\.npz$", f)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def taus_for(d, dirn, model, proto, seed, budget):
    """[(danh sach run test, tau)] cho mot seed, xu ly ca giao thuc 1 phan hoach."""
    z = load(dirn, model, proto, seed)
    if z is None:
        return None, []
    RM, fold = z["RM"], z["fold"]
    tested = np.where(fold >= 0)[0]
    folds = sorted(set(fold[tested].tolist()))

    if proto in SINGLE or len(folds) < 2:
        # muon tau tu fam cung mo hinh cung seed (Muc 3.5)
        zf = load(dirn, model, "fam", seed)
        if zf is None:
            return RM, []
        RMf, foldf = zf["RM"], zf["fold"]
        peakf = np.array([RMf[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
        calf = np.where(foldf >= 0)[0]
        tau = pick_tau(d, RMf, peakf, calf, budget)
        return RM, ([(list(tested), tau)] if tau is not None else [])

    peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
    out = []
    for k in folds:
        te = [i for i in tested if fold[i] == k]
        cal = np.array([i for i in tested if fold[i] != k], int)
        tau = pick_tau(d, RM, peak, cal, budget)
        if tau is not None:
            out.append((te, tau))
    return RM, out


def measure(d, dirn, model, proto, budget, skip, cutoff_s=None, CUM=None):
    """Return a dict of measurements pooled over every seed and fold."""
    acc = collections.defaultdict(list)
    ndet = ntot = 0
    for s in seeds_of(dirn, model, proto):
        RM, groups = taus_for(d, dirn, model, proto, s, budget)
        if RM is None:
            continue
        for te, tau in groups:
            for i in te:
                if d.y[i] != 1 or i in skip:
                    continue
                ntot += 1
                last = max(int(d.L[i]) - 1, 0)
                j = tix(RM, d.L, i, tau)
                end = j if j >= 0 else last
                if j >= 0:
                    ndet += 1
                    acc["lat"].append(j * WIN)
                acc["E"].append(float(d.CUMD[i, end]) * 4096 / 1e6)
                if cutoff_s is not None:
                    jc = min(int(round(cutoff_s / WIN)), last)
                    acc["E_cut"].append(float(d.CUMD[i, jc]) * 4096 / 1e6)
                if CUM:
                    if "Db" in CUM:
                        acc["Eb"].append(float(CUM["Db"][i, end]) / 1e6)
                        if cutoff_s is not None:
                            jc = min(int(round(cutoff_s / WIN)), last)
                            acc["Eb_cut"].append(float(CUM["Db"][i, jc]) / 1e6)
                    if "Ds" in CUM and "Dn" in CUM:
                        tot = float(CUM["Ds"][i, last])
                        acc["ops_per_MB"].append(
                            float(CUM["Dn"][i, last]) / max(tot / 1e6, 1e-9))
    acc["_n"] = [ntot]; acc["_det"] = [ndet]
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch2")
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--model", default="gbdt")
    ap.add_argument("--ref", default="fam", help="giao thuc goc")
    ap.add_argument("--tgt", default="hw", help="giao thuc dich")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--exclude-rid", dest="excl", default=None)
    a = ap.parse_args()

    d = Data([a.npz])
    z = np.load(a.npz, allow_pickle=True)
    CUM = {k: np.cumsum(z[k], 1) for k in ("Db", "Dn", "Ds") if k in z.files}
    rid = [str(v) for v in z["rid"]]
    skip = {i for i, r in enumerate(rid) if a.excl and a.excl in r}

    ref = measure(d, a.dir, a.model, a.ref, a.budget, skip, None, CUM)
    if not ref["lat"]:
        print(f"giao thuc goc '{a.ref}' khong co run nao vuot nguong"); return 1
    T = float(np.mean(ref["lat"]))
    tgt = measure(d, a.dir, a.model, a.tgt, a.budget, skip, T, CUM)
    if not tgt["E"]:
        print(f"giao thuc dich '{a.tgt}' khong cham run nao"); return 1

    m = lambda ac, k: (float(np.mean(ac[k])) if ac[k] else float("nan"))
    print(f"\n{a.model}, b={a.budget}, moc thoi gian = do tre trung binh cua "
          f"'{a.ref}' = {T:.2f} s")
    if skip: print(f"da loai {len(skip)} run hong")
    print(f"\n{'':24s} {a.ref:>12s} {a.tgt:>12s}")
    print("-" * 52)
    print(f"{'so lan cham':24s} {ref['_n'][0]:12d} {tgt['_n'][0]:12d}")
    print(f"{'ti le phat hien':24s} "
          f"{ref['_det'][0]/max(ref['_n'][0],1):12.3f} "
          f"{tgt['_det'][0]/max(tgt['_n'][0],1):12.3f}")
    print(f"{'do tre vuot nguong (s)':24s} {m(ref,'lat'):12.2f} {m(tgt,'lat'):12.2f}")
    print(f"{'E tai thoi diem vuot':24s} {m(ref,'E'):12.1f} {m(tgt,'E'):12.1f}")
    print(f"{'E tai moc '+f'{T:.1f}s':24s} {'(la cot trai)':>12s} "
          f"{m(tgt,'E_cut'):12.1f}")
    if tgt.get("Eb"):
        print(f"{'E theo byte, luc vuot':24s} {m(ref,'Eb'):12.1f} {m(tgt,'Eb'):12.1f}")
        print(f"{'E theo byte, tai moc':24s} {'(la cot trai)':>12s} "
              f"{m(tgt,'Eb_cut'):12.1f}")
    if tgt.get("ops_per_MB"):
        print(f"{'lenh ghi tren moi MB':24s} {m(ref,'ops_per_MB'):12.1f} "
              f"{m(tgt,'ops_per_MB'):12.1f}")

    e_ref, e_cut, e_tgt = m(ref, 'E'), m(tgt, 'E_cut'), m(tgt, 'E')
    print(f"\nPHAN TACH he so tong {e_tgt/max(e_ref,1e-9):.1f}x:")
    print(f"  ban than cac run ghi nhieu hon : {e_cut/max(e_ref,1e-9):6.2f}x  "
          f"(E tai cung moc thoi gian)")
    print(f"  vuot nguong muon hon           : {e_tgt/max(e_cut,1e-9):6.2f}x  "
          f"(cung tap run, chi khac thoi diem)")
    if tgt.get("Eb"):
        b_ref, b_cut, b_tgt = m(ref,'Eb'), m(tgt,'Eb_cut'), m(tgt,'Eb')
        print(f"\nTheo BYTE THAT, he so tong {b_tgt/max(b_ref,1e-9):.1f}x:")
        print(f"  ban than cac run               : {b_cut/max(b_ref,1e-9):6.2f}x")
        print(f"  vuot nguong muon hon           : {b_tgt/max(b_cut,1e-9):6.2f}x")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
