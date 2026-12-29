#!/usr/bin/env python3
"""
exp_abl_nested.py  --  corrected ablation (paper Table 1) + a reproducible
replacement for Figure 2.

FIXES TWO THINGS
================

(1) THRESHOLD LEAK  (reviewer item 2.5)  -- same bug as exp_final3.py
    exp_abl.py lines 92-100:
        taus = np.quantile(peak[OI], ...)
        fp   = [... over BENI ...]        # all benign executions
        mb   = [... over RANI ...]        # all ransomware executions
        MB[g].append(mb[ok[np.argmin(mb[ok])]])   # <- min over the test set
    Every MB number in Table 1 (375 / 222 / 61) was selected to be the minimum
    over ~161 candidate thresholds evaluated on the executions being reported.
    Here tau for fold k is chosen using only the other five folds.

(2) THE RANDOM-TIMING BASELINE  (paper Figure 2: "83% blocking, 385 MB")
    Neither 385 nor a 0.83 blocking rate appears anywhere in the codebase, and
    exp_final3.py line 87 used q = the FALSE-POSITIVE rate as the random
    blocking probability, which is not "the same blocking rate" at all.
    This script computes the honest version: the random policy blocks at a
    uniformly random window with probability equal to the LEARNED policy's
    measured detection rate on the same held-out executions. That is what
    "동일한 차단율을 유지하면서" actually means, and it is reproducible.

USAGE
    cd ~/doan_ransomware
    python exp_abl_nested.py --seeds 2        # smoke test (~1 min)
    python exp_abl_nested.py --seeds 10       # final numbers
    python exp_abl_nested.py --seeds 10 --models cnn transformer
"""

import os, csv, json, time, argparse, collections
import numpy as np, torch, torch.nn as nn
from scipy.stats import rankdata, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--models', nargs='+', default=['cnn'])
ap.add_argument('--npz', default='ransmap_ext.npz')
ap.add_argument('--budget', type=float, default=0.05)
ap.add_argument('--no-cache', action='store_true')
A = ap.parse_args()

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
ROOT = os.path.expanduser('~/doan_ransomware')
RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)

Z = np.load(os.path.join(ROOT, A.npz), allow_pickle=True)
XA, D, L, y, app, coh = (Z['X'].astype(np.float32), Z['D'], Z['L'],
                         Z['y'], Z['app'], Z['coh'])
N, T, KF = XA.shape
RAN = ['Conti', 'Darkside', 'LockBit', 'REvil', 'Ryuk', 'WannaCry']
BEN = ['AESCrypt', 'Firefox', 'Idle', 'Office', 'SDelete', 'Zip']
VALID = (np.arange(T)[None, :] < L[:, None])
CUMD = np.cumsum(D, 1); TOTAL = D.sum(1)
OI = np.where(coh == 'orig-i3')[0]
VAR = np.where(coh == 'var-i3')[0]
BENI = [i for i in OI if y[i] == 0]
RANI = [i for i in OI if y[i] == 1]
EP, K = 50, 2
SEEDS = list(range(A.seeds))
BEST = json.load(open(os.path.join(RES, 'best_cfg5.json')))

# only the three subsets the paper's Table 1 reports, plus the two extras
SUB = {'W  (ghi)':            list(range(0, 16)),
       'W+R (ghi+doc)':       list(range(0, 22)),
       'W+O (ghi+chong lap)': list(range(0, 16)) + [22, 23],
       'W+R+O':               list(range(0, 24))}
if KF >= 30:
    SUB['TAT CA (30)'] = list(range(0, 30))

print(f'device={DEV}  N={N} T={T} KF={KF}  |OI|={len(OI)} '
      f'(benign {len(BENI)}, ransom {len(RANI)})  seeds={len(SEEDS)}  '
      f'budget={A.budget}')


# ------------------------------------------------------------- models
class Cnn(nn.Module):
    def __init__(s, F, d, l):
        super().__init__(); ch = [F] + [d] * l; b = []
        for a, c in zip(ch[:-1], ch[1:]):
            b += [nn.Conv1d(a, c, 5, padding=4), nn.ReLU(), nn.Dropout(0.1)]
        s.c = nn.Sequential(*b); s.o = nn.Linear(d, 1)
    def forward(s, x):
        return s.o(s.c(x.transpose(1, 2))[:, :, :x.shape[1]]
                   .transpose(1, 2)).squeeze(-1)


class Tr(nn.Module):
    def __init__(s, F, d, h, l):
        super().__init__(); s.i = nn.Linear(F, d)
        s.p = nn.Parameter(torch.randn(1, T, d) * 0.02)
        s.e = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, h, d * 4, 0.1,
                                       batch_first=True, norm_first=True), l)
        s.o = nn.Linear(d, 1)
    def forward(s, x):
        t = x.shape[1]; z = s.i(x) + s.p[:, :t]
        cm = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), 1)
        return s.o(s.e(z, mask=cm)).squeeze(-1)


def fit(mdl, cols, tr, seed, cfg):
    torch.manual_seed(seed); np.random.seed(seed)
    Xs = XA[:, :, cols]
    v = Xs[tr][VALID[tr]]; mu, sd = v.mean(0), v.std(0) + 1e-6
    xa = torch.tensor((Xs - mu) / sd).to(DEV)
    lab = torch.tensor(y.astype(np.float32)).to(DEV)
    msk = torch.tensor(VALID.astype(np.float32)).to(DEV)
    m = (Cnn(len(cols), cfg['d'], cfg['l']) if mdl == 'cnn'
         else Tr(len(cols), cfg['d'], 4, cfg['l'])).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), cfg['lr'], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
    pos = y[tr].mean()
    lf = nn.BCEWithLogitsLoss(
        reduction='none',
        pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)).to(DEV))
    tt = torch.tensor(tr).to(DEV)
    for _ in range(EP):
        m.train()
        for b in tt[torch.randperm(len(tt), device=DEV)].split(32):
            o = m(xa[b]); w = msk[b]
            loss = (lf(o, lab[b][:, None].expand_as(o)) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
    m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(xa)).cpu().numpy()
    p[~VALID] = 0.0
    return p


def conf(p):
    s = p.copy()
    for k in range(1, K):
        s[:, k:] = np.minimum(s[:, k:], p[:, :-k])
    s[:, :K - 1] = 0.0
    return s


def rmx(s):
    r = np.zeros_like(s)
    for i in range(N):
        n = int(L[i]); r[i, :n] = np.maximum.accumulate(s[i, :n])
        r[i, n:] = r[i, n - 1]
    return r


def tix(RM, i, tau):
    n = int(L[i])
    j = int(np.searchsorted(RM[i, :n], tau, side='left'))
    return j if j < n else -1


def auc(peak, idx):
    v = peak[idx]; lab = y[idx]
    r = rankdata(v); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dmg(i, j):
    """MB written before the block (or the whole execution if never blocked)."""
    return float((CUMD[i, j] if j >= 0 else TOTAL[i]) * 4096 / 1e6)


def pooled(mdl, cols, seed, tag):
    p = os.path.join(RES, f'RMabl_{tag}_seed{seed}.npz')
    if not A.no_cache and os.path.exists(p):
        z = np.load(p); return z['RM'], z['fold']
    RM = np.zeros((N, T), np.float32); fold = np.full(N, -1, np.int8)
    for k in range(6):
        tr = np.array([i for i in OI if app[i] not in (RAN[k], BEN[k])])
        te = np.array([i for i in OI if app[i] in (RAN[k], BEN[k])])
        r = rmx(conf(fit(mdl, cols, tr, seed, BEST['%s|%d' % (mdl, k)])))
        RM[te] = r[te]; fold[te] = k
        if k == 0:
            RM[VAR] = r[VAR]
    np.savez_compressed(p, RM=RM, fold=fold)
    return RM, fold


def pick_tau(RM, peak, cal, cal_b, cal_r, g, n_grid=161):
    """Choose tau on CALIBRATION executions only."""
    if not len(cal_b) or not len(cal_r):
        return None
    taus = np.unique(np.quantile(peak[cal], np.linspace(0, 1, n_grid)))
    fp = np.array([np.mean([tix(RM, i, t_) >= 0 for i in cal_b])
                   for t_ in taus])
    ok = np.where(fp <= g)[0]
    if not len(ok):
        return None
    mb = np.array([np.mean([dmg(i, tix(RM, i, taus[j])) for i in cal_r])
                   for j in ok])
    return float(taus[ok[int(np.argmin(mb))]])


# ------------------------------------------------------------------ run
t0 = time.time()
rows = []
g = A.budget

for name, cols in SUB.items():
    for mdl in A.models:
        tag = f"{mdl}_{name.split()[0].replace('+','')}_{len(cols)}"
        AUCs = []
        old_mb, new_mb = [], []          # per seed, mean over executions
        new_fp, new_dr = [], []
        rnd_mb = []
        ex_new = collections.defaultdict(list)   # per execution, across seeds
        ex_rnd = collections.defaultdict(list)
        fam_hit = collections.defaultdict(list)

        for seed in SEEDS:
            RM, fold = pooled(mdl, cols, seed, tag)
            peak = np.array([RM[i, int(L[i]) - 1] for i in range(N)])
            AUCs.append(auc(peak, OI))
            rng = np.random.RandomState(seed)

            # ---------- OLD (biased) : tau on all of OI ----------
            tau_o = pick_tau(RM, peak, OI, BENI, RANI, g)
            if tau_o is not None:
                old_mb.append(np.mean([dmg(i, tix(RM, i, tau_o))
                                       for i in RANI]))

            # ---------- NEW (nested) : tau per fold from other folds ----
            dm, hits, fps = [], [], []
            for k in range(6):
                te_k = [i for i in OI if fold[i] == k]
                cal = np.array([i for i in OI if fold[i] != k])
                cal_b = [i for i in cal if y[i] == 0]
                cal_r = [i for i in cal if y[i] == 1]
                tau_k = pick_tau(RM, peak, cal, cal_b, cal_r, g)
                if tau_k is None:
                    continue
                for i in te_k:
                    j = tix(RM, i, tau_k)
                    if y[i] == 1:
                        d = dmg(i, j); dm.append(d); ex_new[i].append(d)
                        hits.append(1.0 if j >= 0 else 0.0)
                        fam_hit[str(app[i])].append(1.0 if j >= 0 else 0.0)
                    else:
                        fps.append(1.0 if j >= 0 else 0.0)
                        fam_hit[str(app[i])].append(1.0 if j >= 0 else 0.0)
            if not dm:
                continue
            new_mb.append(np.mean(dm))
            new_dr.append(np.mean(hits))
            new_fp.append(np.mean(fps) if fps else np.nan)

            # ---------- RANDOM TIMING matched on the BLOCKING RATE -------
            # This is the honest Figure-2 baseline: same probability of
            # blocking, but the moment is chosen uniformly at random.
            pblock = np.mean(hits)
            rv = []
            for i in RANI:
                n = int(L[i])
                rv.append(np.mean([dmg(i, rng.randint(0, n))
                                   if rng.rand() < pblock else dmg(i, -1)
                                   for _ in range(500)]))
                ex_rnd[i].append(rv[-1])
            rnd_mb.append(np.mean(rv))

        if not new_mb:
            continue
        rows.append(dict(
            sub=name, model=mdl, dim=len(cols),
            auc=float(np.mean(AUCs)),
            auc_ci=float(1.96 * np.std(AUCs, ddof=1) / np.sqrt(len(AUCs)))
            if len(AUCs) > 1 else 0.0,
            mb_old=float(np.mean(old_mb)) if old_mb else np.nan,
            mb_new=float(np.mean(new_mb)),
            mb_new_ci=float(1.96 * np.std(new_mb, ddof=1) / np.sqrt(len(new_mb)))
            if len(new_mb) > 1 else 0.0,
            fp_real=float(np.nanmean(new_fp)),
            detect=float(np.mean(new_dr)),
            mb_rnd=float(np.mean(rnd_mb)),
            ex_new={i: float(np.mean(v)) for i, v in ex_new.items()},
            ex_rnd={i: float(np.mean(v)) for i, v in ex_rnd.items()},
            fam={a: float(np.mean(fam_hit[a])) for a in RAN + BEN
                 if fam_hit[a]},
        ))
        print(f'  {name:22s} {mdl:12s} AUC {np.mean(AUCs):.3f}  '
              f'MB old {np.mean(old_mb) if old_mb else float("nan"):5.0f} -> '
              f'new {np.mean(new_mb):5.0f}   ({time.time()-t0:.0f}s)',
              flush=True)


# --------------------------------------------------------------- report
print('\n' + '=' * 92)
print(f'TABLE 1 (corrected)   budget FP<={g*100:.0f}%   {len(SEEDS)} seeds')
print('=' * 92)
print(f"{'feature set':<24}{'dim':>5}{'AUC':>16}{'MB old':>9}{'MB new':>16}"
      f"{'FP real':>9}{'detect':>8}")
for r in rows:
    print(f"{r['sub']:<24}{r['dim']:>5}"
          f"{r['auc']:>10.3f}+/-{r['auc_ci']:<5.3f}"
          f"{r['mb_old']:>9.0f}"
          f"{r['mb_new']:>10.0f}+/-{r['mb_new_ci']:<5.0f}"
          f"{r['fp_real']:>9.3f}{r['detect']*100:>7.0f}%")

print('\n' + '=' * 92)
print('FIGURE 2 (reproducible replacement for the untraceable 83% / 385 MB)')
print('=' * 92)
full = rows[-1]
print(f"  feature set          : {full['sub']}")
print(f"  no response          : {np.mean([dmg(i,-1) for i in RANI]):.0f} MB")
print(f"  random timing        : {full['mb_rnd']:.0f} MB   "
      f"(blocking rate matched at {full['detect']*100:.0f}%)")
print(f"  proposed             : {full['mb_new']:.0f} MB")

a = np.array([full['ex_rnd'][i] for i in sorted(full['ex_new'])
              if i in full['ex_rnd']])
b = np.array([full['ex_new'][i] for i in sorted(full['ex_new'])
              if i in full['ex_rnd']])
if len(a) > 1:
    st, pv = wilcoxon(a, b, alternative='two-sided', zero_method='wilcox')
    dd = a - b; dd = dd[dd != 0]; rr = rankdata(np.abs(dd))
    rb = (rr[dd > 0].sum() - rr[dd < 0].sum()) / rr.sum()
    print(f"  Wilcoxon             : n={len(b)} executions, two-sided, "
          f"p={pv:.2e}, rank-biserial={rb:+.3f}")
    print(f"  proposed median      : {np.median(b):.0f} MB "
          f"(mean {b.mean():.0f} MB)")

print('\n=== per-family activation rate (nested tau) ===')
for r in rows:
    print(f"  {r['sub']:<24}" +
          ' '.join(f"{a}:{100*r['fam'].get(a,float('nan')):.0f}%"
                   for a in RAN))

out = os.path.join(RES, 'ablation_nested.csv')
with open(out, 'w', newline='') as fh:
    keys = ['sub', 'model', 'dim', 'auc', 'auc_ci', 'mb_old', 'mb_new',
            'mb_new_ci', 'fp_real', 'detect', 'mb_rnd']
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in keys})
print(f'\nsaved -> {out}\ntotal {time.time()-t0:.0f}s')
