#!/usr/bin/env python3
"""
exp_final3_nested.py  --  drop-in replacement for the threshold selection in
exp_final3.py, fixing the data leak reported as reviewer item 2.5.

WHAT WAS WRONG
--------------
exp_final3.py lines 73-82:

    taus = np.unique(np.quantile(peak[OI], np.linspace(0, 1, 201)))
    fp   = [... over BENI ...]        # ALL benign executions in OI
    los  = [... over RANI ...]        # ALL ransomware executions in OI
    ok   = np.where(fp <= g)[0]
    j    = ok[int(np.argmin(los[ok]))]   # <-- picks the tau that MINIMISES
                                         #     the very number being reported,
                                         #     on the very executions being
                                         #     reported

The damage figure was then recomputed on those same RANI executions. Scanning
201 candidate thresholds and keeping the best one is a selection procedure; its
result is an optimistically biased estimate, not a held-out one.

WHAT THIS SCRIPT DOES INSTEAD
-----------------------------
Nested threshold selection. For each app-fold k, tau is chosen using ONLY the
out-of-fold scores of the OTHER five folds, then applied to fold k's executions
without further tuning. Fold k's own executions never influence its own tau.

Crucially this needs NO retraining: RM (the out-of-fold score matrix) is already
correct -- only the threshold step was wrong. RM is cached to disk, so after the
first pass every threshold variant runs in seconds.

The script reports the OLD (biased) and NEW (nested) numbers side by side, so
you can see exactly how much the headline figure moves.

ALSO FIXED
----------
* Wilcoxon sample unit (reviewer item 4.2). The original pooled 5 seeds x every
  execution into one vector, so each execution appeared 5 times and n was
  inflated ~5x with non-independent samples. Here seeds are averaged per
  execution first, giving n = number of ransomware executions.
* SEEDS is 10, matching what the paper claims.

USAGE
    cd ~/doan_ransomware
    python exp_final3_nested.py                # full run (first pass trains)
    python exp_final3_nested.py --seeds 3      # quick smoke test first
"""

import os, json, time, argparse, collections
import numpy as np, torch, torch.nn as nn
from scipy.stats import wilcoxon, rankdata

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--npz', default='ransmap_ext.npz')
ap.add_argument('--no-cache', action='store_true')
A = ap.parse_args()

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
ROOT = os.path.expanduser('~/doan_ransomware')
CACHE = os.path.join(ROOT, 'results')
os.makedirs(CACHE, exist_ok=True)

Z = np.load(os.path.join(ROOT, A.npz), allow_pickle=True)
XA, D, L, y, app, coh = (Z['X'].astype(np.float32), Z['D'], Z['L'],
                         Z['y'], Z['app'], Z['coh'])
N, T, _ = XA.shape
COLS = list(range(24))
RAN = ['Conti', 'Darkside', 'LockBit', 'REvil', 'Ryuk', 'WannaCry']
BEN = ['AESCrypt', 'Firefox', 'Idle', 'Office', 'SDelete', 'Zip']
VALID = (np.arange(T)[None, :] < L[:, None])
MBD = np.cumsum(D, 1) * 4096 / 1e6
ED = {i: MBD[i, int(L[i]) - 1] for i in range(N)}
OI = np.where(coh == 'orig-i3')[0]
BENI = [i for i in OI if y[i] == 0]
RANI = [i for i in OI if y[i] == 1]
EP, K = 50, 2
SEEDS = list(range(A.seeds))
TARGETS = [0.017, 0.05, 0.10]
BEST = json.load(open(os.path.join(CACHE, 'best_cfg5.json')))

print(f'device={DEV}  N={N} T={T}  |OI|={len(OI)} '
      f'(benign {len(BENI)}, ransom {len(RANI)})  seeds={len(SEEDS)}')

# ---------------------------------------------------------------- model
# identical to exp_final3.py -- do not change, or RM stops being comparable
class Cnn(nn.Module):
    def __init__(s, F, d, l):
        super().__init__(); ch = [F] + [d] * l; b = []
        for a, c in zip(ch[:-1], ch[1:]):
            b += [nn.Conv1d(a, c, 5, padding=4), nn.ReLU(), nn.Dropout(0.1)]
        s.c = nn.Sequential(*b); s.o = nn.Linear(d, 1)
    def forward(s, x):
        return s.o(s.c(x.transpose(1, 2))[:, :, :x.shape[1]]
                   .transpose(1, 2)).squeeze(-1)


def fit(Xsrc, tr, seed, cfg):
    torch.manual_seed(seed); np.random.seed(seed)
    v = Xsrc[tr][VALID[tr]]; mu, sd = v.mean(0), v.std(0) + 1e-6
    xa = torch.tensor((Xsrc - mu) / sd).to(DEV)
    lab = torch.tensor(y.astype(np.float32)).to(DEV)
    msk = torch.tensor(VALID.astype(np.float32)).to(DEV)
    m = Cnn(Xsrc.shape[2], cfg['d'], cfg['l']).to(DEV)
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


def pooled(Xsrc, seed):
    """Out-of-fold scores + which fold each execution was held out in."""
    RM = np.zeros((N, T), np.float32)
    fold = np.full(N, -1, np.int8)
    for k in range(6):
        tr = np.array([i for i in OI if app[i] not in (RAN[k], BEN[k])])
        te = np.array([i for i in OI if app[i] in (RAN[k], BEN[k])])
        r = rmx(conf(fit(Xsrc, tr, seed, BEST['cnn|%d' % k])))
        RM[te] = r[te]; fold[te] = k
    return RM, fold


def get_RM(Xsrc, seed, tag='x24'):
    p = os.path.join(CACHE, f'RMcache_{tag}_seed{seed}.npz')
    if not A.no_cache and os.path.exists(p):
        z = np.load(p); return z['RM'], z['fold']
    RM, fold = pooled(Xsrc, seed)
    np.savez_compressed(p, RM=RM, fold=fold)
    return RM, fold


# ------------------------------------------------------- threshold logic
def fp_at(RM, tau, idx):
    return float(np.mean([tix(RM, i, tau) >= 0 for i in idx]))


def loss_at(RM, tau, idx):
    out = []
    for i in idx:
        j = tix(RM, i, tau)
        out.append(MBD[i, j] if j >= 0 else ED[i])
    return float(np.mean(out))


def pick_tau(RM, peak, cal_idx, cal_ben, cal_ran, g, n_grid=201):
    """Choose tau on CALIBRATION executions only: lowest damage subject to
    the false-positive budget. Same rule as the original -- the fix is
    *which executions* it is allowed to look at."""
    if not len(cal_ben) or not len(cal_ran):
        return None
    taus = np.unique(np.quantile(peak[cal_idx], np.linspace(0, 1, n_grid)))
    fp = np.array([fp_at(RM, t, cal_ben) for t in taus])
    ok = np.where(fp <= g)[0]
    if not len(ok):
        return None
    los = np.array([loss_at(RM, taus[j], cal_ran) for j in ok])
    return float(taus[ok[int(np.argmin(los))]])


# ---------------------------------------------------------------- run
X24 = XA[:, :, COLS].copy()
t0 = time.time()

# per-execution damage, accumulated as {g: {exec_id: [across seeds]}}
dmg_old = {g: collections.defaultdict(list) for g in TARGETS}
dmg_new = {g: collections.defaultdict(list) for g in TARGETS}
dmg_rnd = {g: collections.defaultdict(list) for g in TARGETS}
fp_old = {g: [] for g in TARGETS}
fp_new = {g: [] for g in TARGETS}

for seed in SEEDS:
    RM, fold = get_RM(X24, seed)
    peak = np.array([RM[i, int(L[i]) - 1] for i in range(N)])
    rng = np.random.RandomState(seed)

    for g in TARGETS:
        # ---- OLD: tau chosen on ALL of OI, evaluated on ALL of OI ----------
        tau_o = pick_tau(RM, peak, OI, BENI, RANI, g)
        if tau_o is not None:
            for i in RANI:
                j = tix(RM, i, tau_o)
                dmg_old[g][i].append(MBD[i, j] if j >= 0 else ED[i])
            fp_old[g].append(fp_at(RM, tau_o, BENI))

        # ---- NEW: per fold, tau from the OTHER folds only -----------------
        fp_hits, seen = [], False
        for k in range(6):
            te_k = [i for i in OI if fold[i] == k]
            cal = np.array([i for i in OI if fold[i] != k])
            cal_b = [i for i in cal if y[i] == 0]
            cal_r = [i for i in cal if y[i] == 1]
            tau_k = pick_tau(RM, peak, cal, cal_b, cal_r, g)
            if tau_k is None:
                continue
            seen = True
            for i in te_k:
                j = tix(RM, i, tau_k)
                if y[i] == 1:
                    dmg_new[g][i].append(MBD[i, j] if j >= 0 else ED[i])
                    # matched random-timing baseline at this fold's own FP rate
                    q = fp_at(RM, tau_k, cal_b)
                    n = int(L[i])
                    dmg_rnd[g][i].append(float(np.mean(
                        [MBD[i, rng.randint(0, n)] if rng.rand() < q else ED[i]
                         for _ in range(500)])))
                else:
                    fp_hits.append(1.0 if j >= 0 else 0.0)
        if seen and fp_hits:
            fp_new[g].append(float(np.mean(fp_hits)))

    print(f'  seed {seed}  ({time.time() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------- report
def mean_per_exec(d):
    """Average across seeds FIRST, so each execution contributes one number."""
    ids = sorted(d.keys())
    return np.array(ids), np.array([np.mean(d[i]) for i in ids])


print('\n' + '=' * 74)
print('THRESHOLD SELECTION: biased (old) vs nested (new)')
print('=' * 74)
print(f"{'FP budget':<12}{'old MB':>10}{'new MB':>10}{'bias':>10}"
      f"{'old FP':>9}{'new FP':>9}")
for g in TARGETS:
    if not dmg_old[g] or not dmg_new[g]:
        print(f'  <={g*100:.1f}%   (no threshold met the budget)')
        continue
    _, o = mean_per_exec(dmg_old[g])
    _, n_ = mean_per_exec(dmg_new[g])
    bias = (n_.mean() - o.mean()) / max(o.mean(), 1e-9) * 100
    print(f'  <={g*100:<9.1f}{o.mean():>10.1f}{n_.mean():>10.1f}'
          f'{bias:>9.1f}%{np.mean(fp_old[g]):>9.3f}{np.mean(fp_new[g]):>9.3f}')

print('\n' + '=' * 74)
print('LEARNED vs RANDOM TIMING  (nested tau, Wilcoxon on EXECUTIONS)')
print('=' * 74)
for g in TARGETS:
    if not dmg_new[g] or not dmg_rnd[g]:
        continue
    ids_a, a = mean_per_exec(dmg_rnd[g])      # random
    ids_b, b = mean_per_exec(dmg_new[g])      # learned
    keep = np.isin(ids_a, ids_b)
    a = a[keep]
    st, pv = wilcoxon(a, b, alternative='two-sided', zero_method='wilcox')
    dd = a - b; dd = dd[dd != 0]; rr = rankdata(np.abs(dd))
    rb = (rr[dd > 0].sum() - rr[dd < 0].sum()) / rr.sum()
    # bootstrap CI over executions
    rs = np.random.RandomState(0)
    boot = [np.mean(b[rs.randint(0, len(b), len(b))]) for _ in range(10000)]
    print(f'  FP<={g*100:.1f}%  random {a.mean():.0f} MB  vs  learned '
          f'{b.mean():.1f} MB  [95% CI {np.percentile(boot,2.5):.1f}, '
          f'{np.percentile(boot,97.5):.1f}]')
    print(f'            n={len(b)} executions   p={pv:.2e}   '
          f'rank-biserial={rb:+.3f}   (two-sided)')

print(f'\ntotal {time.time() - t0:.0f}s')
print("""
NOTE ON THE NESTED SCHEME
  tau for fold k comes from the other folds' out-of-fold scores. Those scores
  were produced by models that may have seen fold k's apps during training, so
  the isolation is one step weaker than a fully separate calibration cohort.
  It is the standard nested-CV approximation and it removes the direct
  selection bias, which was the actual problem. State it in one line in 3.1
  rather than claiming perfect independence.
""")
