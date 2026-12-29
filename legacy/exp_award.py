#!/usr/bin/env python3
"""
exp_award.py -- the three experiments that turn "Accept" into "award candidate".

Produces, in one run:

  TABLE A  Direct baseline comparison at a common operating point
           -> the "same AUC, different damage" evidence
  TABLE B  FPR budget sweep (1 / 2 / 5 / 10%) : realized FPR, detection, damage
           -> the operating trade-off curve
  TABLE C  Per-family: detection rate, damage, detection latency
           -> turns Ryuk from a vague weakness into a structured failure mode

Everything runs through the SAME verified path as the paper:
    conf() -> rmx() -> nested out-of-fold tau -> damage accounting
so every number is directly comparable to Table 1 / Table 2 of the manuscript.

ON THE "ORIGINAL RanSMAP DETECTOR"
  The RanSMAP repository publishes the dataset only -- no detector source.
  A faithful reproduction is therefore not possible, and claiming one would be
  indefensible. The honest stand-ins are:
    - 22-dim CNN (same architecture, no cross-stream) -- already Table 1 row 2
    - generic learners on the same 24 features (below)
  Label them as such in the paper. Do not write "we compare against [1]".

USAGE
    cd ~/doan_ransomware && source venv/bin/activate
    python exp_award.py --seeds 3      # smoke test, ~10 min
    python exp_award.py --seeds 10     # final, ~40 min
"""

import os, csv, json, time, argparse, warnings, collections
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--npz', default='ransmap_ext.npz')
ap.add_argument('--budgets', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.10])
ap.add_argument('--main-budget', type=float, default=0.05)
A = ap.parse_args()

ROOT = os.path.expanduser('~/doan_ransomware')
RES = os.path.join(ROOT, 'results')

Z = np.load(os.path.join(ROOT, A.npz), allow_pickle=True)
XA, D, L, y, app, coh = (Z['X'].astype(np.float32), Z['D'], Z['L'],
                         Z['y'], Z['app'], Z['coh'])
W = float(Z['W']) if 'W' in Z else 0.5
N, T, KF = XA.shape
RAN = ['Conti', 'Darkside', 'LockBit', 'REvil', 'Ryuk', 'WannaCry']
BEN = ['AESCrypt', 'Firefox', 'Idle', 'Office', 'SDelete', 'Zip']
VALID = (np.arange(T)[None, :] < L[:, None])
CUMD = np.cumsum(D, 1); TOTAL = D.sum(1)
OI = np.where(coh == 'orig-i3')[0]
BENI = [i for i in OI if y[i] == 0]
RANI = [i for i in OI if y[i] == 1]
K = 2
COLS = list(range(24))
COLS22 = list(range(22))          # no cross-stream
CROSS = [22, 23]
SEEDS = list(range(A.seeds))

print(f'N={N} T={T} KF={KF} W={W}s  |OI|={len(OI)} '
      f'(benign {len(BENI)}, ransom {len(RANI)})  seeds={len(SEEDS)}')


# ============================================================ shared path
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


def dmg(i, j):
    return float((CUMD[i, j] if j >= 0 else TOTAL[i]) * 4096 / 1e6)


def auc_exec(peak, idx):
    v = peak[idx]; lab = y[idx]
    r = rankdata(v); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pick_tau(RM, peak, cal, cal_b, cal_r, budget, n_grid=161):
    if len(cal_b) == 0 or len(cal_r) == 0:
        return None
    taus = np.unique(np.quantile(peak[cal], np.linspace(0, 1, n_grid)))
    fp = np.array([np.mean([tix(RM, i, t_) >= 0 for i in cal_b]) for t_ in taus])
    ok = np.where(fp <= budget)[0]
    if len(ok) == 0:
        return None
    mb = np.array([np.mean([dmg(i, tix(RM, i, taus[j])) for i in cal_r]) for j in ok])
    return float(taus[ok[int(np.argmin(mb))]])


def evaluate(RM, fold, budget, per_family=False):
    """Nested evaluation at one FP budget. Returns aggregate (+ per-family)."""
    peak = np.array([RM[i, int(L[i]) - 1] for i in range(N)])
    dm, hits, fps, lat = [], [], [], []
    fam = collections.defaultdict(lambda: {'hit': [], 'dmg': [], 'lat': []})
    for k in range(6):
        te_k = [i for i in OI if fold[i] == k]
        cal = np.array([i for i in OI if fold[i] != k])
        cal_b = [i for i in cal if y[i] == 0]
        cal_r = [i for i in cal if y[i] == 1]
        tau = pick_tau(RM, peak, cal, cal_b, cal_r, budget)
        if tau is None:
            continue
        for i in te_k:
            j = tix(RM, i, tau)
            if y[i] == 1:
                d = dmg(i, j); fired = j >= 0
                dm.append(d); hits.append(1.0 if fired else 0.0)
                if fired:
                    lat.append(j * W)
                if per_family:
                    f = fam[str(app[i])]
                    f['hit'].append(1.0 if fired else 0.0); f['dmg'].append(d)
                    if fired:
                        f['lat'].append(j * W)
            else:
                fps.append(1.0 if j >= 0 else 0.0)
                if per_family:
                    fam[str(app[i])]['hit'].append(1.0 if j >= 0 else 0.0)
    if not dm:
        return None
    out = dict(auc=auc_exec(peak, OI), damage=float(np.mean(dm)),
               damage_med=float(np.median(dm)), detect=float(np.mean(hits)),
               fp=float(np.mean(fps)) if fps else np.nan,
               lat=float(np.median(lat)) if lat else np.nan)
    if per_family:
        out['fam'] = {a: {'hit': float(np.mean(v['hit'])) if v['hit'] else np.nan,
                          'dmg': float(np.mean(v['dmg'])) if v['dmg'] else np.nan,
                          'lat': float(np.median(v['lat'])) if v['lat'] else np.nan}
                      for a, v in fam.items()}
    return out


# ============================================================ score builders
def windows_of(execs, cols):
    xs, ys = [], []
    for i in execs:
        n = int(L[i])
        xs.append(XA[i, :n][:, cols]); ys.append(np.full(n, y[i], np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def _window_clf(make, tr, seed, cols):
    Xw, yw = windows_of(tr, cols)
    sc = StandardScaler().fit(Xw)
    clf = make(seed); clf.fit(sc.transform(Xw), yw)
    P = np.zeros((N, T), np.float32)
    for i in range(N):
        n = int(L[i])
        P[i, :n] = clf.predict_proba(sc.transform(XA[i, :n][:, cols]))[:, 1]
    return P


def b_cross_rule(tr, seed):
    P = np.zeros((N, T), np.float32)
    for i in range(N):
        n = int(L[i]); P[i, :n] = XA[i, :n][:, CROSS].mean(axis=1)
    return P


def b_logreg(tr, seed):
    return _window_clf(lambda s: LogisticRegression(max_iter=1000, random_state=s),
                       tr, seed, COLS)


def b_rf(tr, seed):
    return _window_clf(lambda s: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=s),
        tr, seed, COLS)


def b_mlp(tr, seed):
    return _window_clf(lambda s: MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True,
        random_state=s), tr, seed, COLS)


def b_rf22(tr, seed):
    """Same learner, cross-stream features removed -- isolates the feature."""
    return _window_clf(lambda s: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=s),
        tr, seed, COLS22)


BUILDERS = {
    '교차 규칙 (무학습)': (b_cross_rule, True),   # True = deterministic
    '로지스틱 회귀':      (b_logreg, False),
    'RF (교차 제외, 22)': (b_rf22, False),
    'RF (24)':            (b_rf, False),
    'MLP (24)':           (b_mlp, False),
}


def build_RM(builder, seed):
    RM = np.zeros((N, T), np.float32); fold = np.full(N, -1, np.int8)
    for k in range(6):
        tr = np.array([i for i in OI if app[i] not in (RAN[k], BEN[k])])
        te = [i for i in OI if app[i] in (RAN[k], BEN[k])]
        r = rmx(conf(builder(tr, seed)))
        RM[te] = r[te]; fold[te] = k
    return RM, fold


def cnn_cached(seed):
    p = os.path.join(RES, f'RMabl_cnn_W+R+O_24_seed{seed}.npz')
    if not os.path.exists(p):
        return None, None
    z = np.load(p); return z['RM'], z['fold']


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return (v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 \
        else (float(v.mean()) if len(v) else np.nan, 0.0)


# ================================================================== run
t0 = time.time()
g = A.main_budget
store = {}            # method -> list of per-seed results (main budget)
cnn_rm = {}           # seed -> (RM, fold)

for name, (fn, det) in BUILDERS.items():
    accs = []
    for seed in SEEDS:
        RM, fold = build_RM(fn, seed)
        r = evaluate(RM, fold, g)
        if r:
            accs.append(r)
        if det:
            break
    if accs:
        store[name] = accs
        print(f'  {name:20s} AUC {np.mean([a["auc"] for a in accs]):.3f}  '
              f'({time.time()-t0:.0f}s)', flush=True)

cnn = []
for seed in SEEDS:
    RM, fold = cnn_cached(seed)
    if RM is None:
        continue
    cnn_rm[seed] = (RM, fold)
    r = evaluate(RM, fold, g)
    if r:
        cnn.append(r)
if cnn:
    store['제안 기법 (CNN 24)'] = cnn
    print(f'  {"제안 기법 (CNN 24)":20s} AUC {np.mean([a["auc"] for a in cnn]):.3f}  (cache)')
else:
    print('  ! CNN cache missing — run:  python exp_abl_nested.py --seeds 10')


# ---------------------------------------------------------- TABLE A
print('\n' + '=' * 84)
print(f'TABLE A — 동일 운영점 직접 비교 (오탐 예산 {g*100:.0f}%, {len(SEEDS)}시드)')
print('=' * 84)
print(f"{'방법':<22}{'AUC':>15}{'탐지율':>9}{'실현오탐':>10}"
      f"{'변경량(MB)':>15}{'중앙값':>8}")
for name, accs in store.items():
    a, ac = ci([x['auc'] for x in accs]); d, dc = ci([x['damage'] for x in accs])
    print(f'{name:<22}{a:>9.3f}±{ac:<5.3f}'
          f'{100*ci([x["detect"] for x in accs])[0]:>8.0f}%'
          f'{100*ci([x["fp"] for x in accs])[0]:>9.1f}%'
          f'{d:>9.0f}±{dc:<5.0f}'
          f'{ci([x["damage_med"] for x in accs])[0]:>8.0f}')
print('\n  → 이 표의 핵심은 AUC 열이 아니라 변경량 열입니다.')
print('    AUC가 비슷한데 변경량이 크게 다르면, 그 자체가 "AUC로는 부족하다"의 증거입니다.')

# ---------------------------------------------------------- TABLE B
if cnn_rm:
    print('\n' + '=' * 84)
    print('TABLE B — 오탐 예산에 따른 운영 절충 (제안 기법)')
    print('=' * 84)
    print(f"{'목표 오탐':>10}{'실현 오탐':>12}{'탐지율':>10}"
          f"{'변경량(MB)':>15}{'중앙값':>9}{'탐지지연(s)':>12}")
    rows_b = []
    for b in A.budgets:
        rs = [evaluate(RM, fold, b) for RM, fold in cnn_rm.values()]
        rs = [r for r in rs if r]
        if not rs:
            print(f'{100*b:>9.0f}%   (예산을 만족하는 임계값 없음)')
            continue
        d, dc = ci([x['damage'] for x in rs])
        row = dict(budget=b, fp=ci([x['fp'] for x in rs])[0],
                   detect=ci([x['detect'] for x in rs])[0], damage=d, dci=dc,
                   med=ci([x['damage_med'] for x in rs])[0],
                   lat=ci([x['lat'] for x in rs])[0])
        rows_b.append(row)
        print(f'{100*b:>9.0f}%{100*row["fp"]:>11.1f}%{100*row["detect"]:>9.0f}%'
              f'{d:>9.0f}±{dc:<5.0f}{row["med"]:>9.0f}{row["lat"]:>12.1f}')
    print('\n  → 실현 오탐이 목표를 넘는 것은 미관측 계열에 대한 일반화 한계입니다.')
    print('    숨기지 말고 이 표로 보여주면 오히려 신뢰를 얻습니다.')

# ---------------------------------------------------------- TABLE C
if cnn_rm:
    print('\n' + '=' * 84)
    print(f'TABLE C — 계열별 상세 (제안 기법, 오탐 예산 {g*100:.0f}%)')
    print('=' * 84)
    agg = collections.defaultdict(lambda: {'hit': [], 'dmg': [], 'lat': []})
    for RM, fold in cnn_rm.values():
        r = evaluate(RM, fold, g, per_family=True)
        if not r:
            continue
        for a, v in r['fam'].items():
            for kk in ('hit', 'dmg', 'lat'):
                if not np.isnan(v[kk]):
                    agg[a][kk].append(v[kk])
    print(f"{'계열':<14}{'탐지율':>9}{'변경량(MB)':>14}{'탐지지연(s)':>13}")
    for a in RAN:
        if a not in agg:
            continue
        v = agg[a]
        h = 100 * np.mean(v['hit']) if v['hit'] else np.nan
        dd = np.mean(v['dmg']) if v['dmg'] else np.nan
        ll = np.mean(v['lat']) if v['lat'] else np.nan
        print(f'{a:<14}{h:>8.0f}%{dd:>14.0f}{ll:>13.1f}')
    print(f"\n{'정상 프로그램':<14}{'오탐률':>9}")
    for a in BEN:
        if a in agg and agg[a]['hit']:
            print(f'{a:<14}{100*np.mean(agg[a]["hit"]):>8.0f}%')

# ---------------------------------------------------------- save
with open(os.path.join(RES, 'award_tableA.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['method', 'auc', 'auc_ci', 'detect', 'fp', 'damage',
                'damage_ci', 'damage_median'])
    for name, accs in store.items():
        a, ac = ci([x['auc'] for x in accs]); d, dc = ci([x['damage'] for x in accs])
        w.writerow([name, a, ac, ci([x['detect'] for x in accs])[0],
                    ci([x['fp'] for x in accs])[0], d, dc,
                    ci([x['damage_med'] for x in accs])[0]])

print(f'\nsaved -> {os.path.join(RES,"award_tableA.csv")}')
print(f'total {time.time()-t0:.0f}s')
print("""
어느 결과가 나와도 쓸 수 있습니다
  · 다른 모델이 AUC는 비슷한데 변경량이 크면 → 논문의 핵심 주장이 실증됩니다. 최상.
  · 교차 규칙(무학습)이 CNN에 근접하면 → 기여는 '특징'입니다. 그렇게 쓰는 편이 더 깨끗합니다.
  · RF(22)와 RF(24) 차이가 크면 → 교차 스트림 특징이 모델과 무관하게 작동한다는 증거입니다.
쓸 수 없는 유일한 경우는 아무것도 돌리지 않는 것입니다.
""")
