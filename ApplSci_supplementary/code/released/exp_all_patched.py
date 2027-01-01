#!/usr/bin/env python3
"""
exp_all.py -- one runner for every detector x every protocol, with per-window
scores written to disk so the response-policy sweep never needs a retrain.

Built on the verified path of exp_abl_nested.py / exp_award.py:
    builder -> P (N,T) -> conf(K) -> rmx -> tau on held-out calibration -> damage

WHAT IS NEW
  * protocols in one place: fam / famvar / hw / hwonly / rand / mix
  * tau selection has two modes: oof (what the conference paper did) and
    strict (fully nested: the calibration scores come from models that never
    saw the test fold either) -- report the strict numbers in the journal paper
  * every run writes scores/{model}_{protocol}_seed{s}.npz with RM, fold, rid,
    app, coh, so snap_sim2.py and the statistics can be re-run on CPU
  * arm times for the stage-1 threshold are exported per budget

USAGE
  source venv/bin/activate
  python exp_all.py --npz ransmap_ext.npz --models mlp rf cross --protocols fam \
      --seeds 3 --out-dir results/all            # quick check, minutes
  python exp_all.py --npz ransmap_ext.npz ransmap_ext2.npz ransmap_ext3.npz \
      --models cnn transformer lstm gbdt rf mlp logreg cross \
      --protocols fam famvar hw hwonly rand mix --seeds 10 \
      --tau-mode strict --out-dir results/all
  python exp_all.py --selftest                   # synthetic data, no GPU needed
"""

import argparse, collections, json, os, re, sys, time, warnings
import numpy as np
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

RAN = ["Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"]
BEN = ["AESCrypt", "Firefox", "Idle", "Office", "SDelete", "Zip"]
K_CONSEC = 2          # an alarm needs K consecutive windows above tau
CROSS_COLS = [22, 23]
_CFG = None
CUR_FOLD = 0


# ----------------------------------------------------------------- data
class Data:
    def __init__(self, paths):
        Xs, Ds, Ls, ys, apps, cohs, rids = [], [], [], [], [], [], []
        T = 0
        raw = []
        for p in paths:
            z = np.load(p, allow_pickle=True)
            raw.append(z)
            T = max(T, z["X"].shape[1])
        for z in raw:
            X, D = z["X"].astype(np.float32), z["D"]
            n, t, kf = X.shape
            if t < T:                      # pad on the time axis
                X = np.concatenate([X, np.zeros((n, T - t, kf), np.float32)], 1)
                D = np.concatenate([D, np.zeros((n, T - t), D.dtype)], 1)
            Xs.append(X); Ds.append(D)
            Ls.append(z["L"]); ys.append(z["y"])
            apps.append(z["app"].astype(str)); cohs.append(z["coh"].astype(str))
            rids.append(z["rid"].astype(str) if "rid" in z.files
                        else np.array([f"{a}_{i}" for i, a in enumerate(z["app"])]))
        self.X = np.concatenate(Xs); self.D = np.concatenate(Ds)
        self.L = np.concatenate(Ls).astype(int); self.y = np.concatenate(ys).astype(int)
        self.app = np.concatenate(apps); self.coh = np.concatenate(cohs)
        self.rid = np.concatenate(rids)
        self.W = float(raw[0]["W"]) if "W" in raw[0].files else 0.5
        self.N, self.T, self.KF = self.X.shape
        self.CUMD = np.cumsum(self.D, 1)
        self.TOTAL = self.D.sum(1)
        self.fam = np.array([self.family(a) for a in self.app])

    @staticmethod
    def family(a):
        return a.split("_")[0]

    def where(self, pat):
        rx = re.compile(pat)
        return np.array([i for i in range(self.N) if rx.search(self.coh[i])], int)

    def summary(self):
        out = [f"N={self.N} T={self.T} KF={self.KF} W={self.W}s"]
        for c, n in zip(*np.unique(self.coh, return_counts=True)):
            out.append(f"  {c:12s} {n:4d}")
        return "\n".join(out)


# ------------------------------------------------------------ protocols
def make_folds(d, protocol, seed, mix_train="Conti", mix_test="REvil"):
    """Returns [(name, train_idx, test_idx)]."""
    OI = d.where(r"^orig")
    VAR = d.where(r"^var")
    CEL = d.where(r"^cel")
    MIX = d.where(r"mix")
    folds = []

    def oi_train(k):
        return np.array([i for i in OI if d.app[i] not in (RAN[k], BEN[k])], int)

    if protocol == "fam":
        for k in range(6):
            te = np.array([i for i in OI if d.app[i] in (RAN[k], BEN[k])], int)
            folds.append((f"fam{k}:{RAN[k]}+{BEN[k]}", oi_train(k), te))

    elif protocol == "famvar":
        # same training data, but held-out Conti is tested together with its
        # seven variants -- the "unseen variant" condition
        for k in range(6):
            te = [i for i in OI if d.app[i] in (RAN[k], BEN[k])]
            if RAN[k] == "Conti":
                te += list(VAR)
            folds.append((f"famvar{k}:{RAN[k]}+{BEN[k]}", oi_train(k),
                          np.array(sorted(te), int)))

    elif protocol == "hw":
        for k in range(6):
            te = np.array([i for i in CEL if d.app[i] in (RAN[k], BEN[k])], int)
            if len(te):
                folds.append((f"hw{k}:{RAN[k]}+{BEN[k]}", oi_train(k), te))

    elif protocol == "hwonly":
        if len(CEL):
            folds.append(("hwonly", OI, CEL))

    elif protocol == "rand":
        rng = np.random.default_rng(seed)
        idx = OI.copy(); rng.shuffle(idx)
        cut = int(0.8 * len(idx))
        folds.append((f"rand_seed{seed}", idx[:cut], idx[cut:]))

    elif protocol == "mix":
        tr_mix = np.array([i for i in MIX if mix_train in d.app[i]], int)
        te_mix = np.array([i for i in MIX if mix_test in d.app[i]], int)
        neg = np.array([i for i in CEL if d.y[i] == 0], int)
        tr = np.concatenate([OI, tr_mix]) if len(tr_mix) else OI
        te = np.concatenate([te_mix, neg]) if len(te_mix) else neg
        folds.append((f"mix:{mix_train}->{mix_test}", tr, np.sort(te)))

    else:
        raise ValueError(protocol)

    return [(n, tr, te) for n, tr, te in folds if len(tr) and len(te)]


# -------------------------------------------------------------- scoring
def conf(p, k=K_CONSEC):
    s = p.copy()
    for j in range(1, k):
        s[:, j:] = np.minimum(s[:, j:], p[:, :-j])
    s[:, :k - 1] = 0.0
    return s


def rmx(s, L):
    r = np.zeros_like(s)
    for i in range(s.shape[0]):
        n = int(L[i])
        if n <= 0:
            continue
        r[i, :n] = np.maximum.accumulate(s[i, :n])
        r[i, n:] = r[i, n - 1]
    return r


def tix(RM, L, i, tau):
    n = int(L[i])
    j = int(np.searchsorted(RM[i, :n], tau, side="left"))
    return j if j < n else -1


def auc_exec(peak, y, idx):
    v, lab = peak[idx], y[idx]
    n1 = int(lab.sum()); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(v)
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dmg(d, i, j):
    return float((d.CUMD[i, j] if j >= 0 else d.TOTAL[i]) * 4096 / 1e6)


def pick_tau(d, RM, peak, cal, budget, n_grid=161):
    cal_b = [i for i in cal if d.y[i] == 0]
    cal_r = [i for i in cal if d.y[i] == 1]
    if not cal_b or not cal_r:
        return None
    taus = np.unique(np.quantile(peak[cal], np.linspace(0, 1, n_grid)))
    fp = np.array([np.mean([tix(RM, d.L, i, t) >= 0 for i in cal_b]) for t in taus])
    ok = np.where(fp <= budget)[0]
    if not len(ok):
        return None
    mb = np.array([np.mean([dmg(d, i, tix(RM, d.L, i, taus[j])) for i in cal_r])
                   for j in ok])
    return float(taus[ok[int(np.argmin(mb))]])


# --------------------------------------------------------------- models
def windows_of(d, execs, cols):
    xs, ys = [], []
    for i in execs:
        n = int(d.L[i])
        xs.append(d.X[i, :n][:, cols]); ys.append(np.full(n, d.y[i], np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def _sk_window(make, d, tr, seed, cols):
    from sklearn.preprocessing import StandardScaler
    Xw, yw = windows_of(d, tr, cols)
    sc = StandardScaler().fit(Xw)
    clf = make(seed).fit(sc.transform(Xw), yw)
    P = np.zeros((d.N, d.T), np.float32)
    for i in range(d.N):
        n = int(d.L[i])
        if n:
            P[i, :n] = clf.predict_proba(sc.transform(d.X[i, :n][:, cols]))[:, 1]
    return P


def m_cross(d, tr, seed, cols):
    P = np.zeros((d.N, d.T), np.float32)
    for i in range(d.N):
        n = int(d.L[i])
        if n:
            P[i, :n] = d.X[i, :n][:, CROSS_COLS].mean(1)
    return P


def m_logreg(d, tr, seed, cols):
    from sklearn.linear_model import LogisticRegression
    return _sk_window(lambda s: LogisticRegression(max_iter=1000, random_state=s),
                      d, tr, seed, cols)


def m_rf(d, tr, seed, cols):
    from sklearn.ensemble import RandomForestClassifier
    return _sk_window(lambda s: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=s),
        d, tr, seed, cols)


def m_mlp(d, tr, seed, cols):
    from sklearn.neural_network import MLPClassifier
    return _sk_window(lambda s: MLPClassifier(hidden_layer_sizes=(64, 32),
                                              max_iter=120, early_stopping=True,
                                              random_state=s), d, tr, seed, cols)


def m_gbdt(d, tr, seed, cols):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return _sk_window(lambda s: HistGradientBoostingClassifier(random_state=s),
                      d, tr, seed, cols)


# ---- sequence models (torch) -------------------------------------------
def _load_cfg():
    global _CFG
    if _CFG is None:
        p = os.path.join("results", "best_cfg5.json")
        try:
            _CFG = json.load(open(p))
        except Exception:
            _CFG = {}
    return _CFG


def _torch_seq(kind, d, tr, seed, cols, epochs=50):
    """Mirrors fit() in exp_abl_nested.py: per-fold cfg, standardisation,
    dropout 0.1, grad clipping, causal conv via pad-then-crop."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F = len(cols)
    cfg = _load_cfg().get(f"{kind}|{CUR_FOLD}", {})
    dim = int(cfg.get("d", 64)); lay = int(cfg.get("l", 2))
    lr = float(cfg.get("lr", 1e-3))

    class Cnn(nn.Module):
        def __init__(s):
            super().__init__()
            ch = [F] + [dim] * lay; b = []
            for a_, c_ in zip(ch[:-1], ch[1:]):
                b += [nn.Conv1d(a_, c_, 5, padding=4), nn.ReLU(), nn.Dropout(0.1)]
            s.c = nn.Sequential(*b); s.o = nn.Linear(dim, 1)

        def forward(s, x):
            return s.o(s.c(x.transpose(1, 2))[:, :, :x.shape[1]]
                       .transpose(1, 2)).squeeze(-1)

    class Lstm(nn.Module):
        def __init__(s):
            super().__init__()
            s.r = nn.LSTM(F, dim, num_layers=lay, batch_first=True, dropout=0.1 if lay > 1 else 0.0)
            s.o = nn.Linear(dim, 1)

        def forward(s, x):
            return s.o(s.r(x)[0]).squeeze(-1)

    class Tr(nn.Module):
        def __init__(s):
            super().__init__()
            s.i = nn.Linear(F, dim)
            s.p = nn.Parameter(torch.randn(1, d.T, dim) * 0.02)
            s.e = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(dim, 4, dim * 4, 0.1,
                                           batch_first=True, norm_first=True), lay)
            s.o = nn.Linear(dim, 1)

        def forward(s, x):
            t = x.shape[1]; z = s.i(x) + s.p[:, :t]
            cm = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), 1)
            return s.o(s.e(z, mask=cm)).squeeze(-1)

    VALID = (np.arange(d.T)[None, :] < d.L[:, None])
    Xs = d.X[:, :, cols]
    tr = np.asarray(tr)
    v = Xs[tr][VALID[tr]]
    mu, sd = v.mean(0), v.std(0) + 1e-6
    xa = torch.tensor((Xs - mu) / sd).to(dev)
    lab = torch.tensor(d.y.astype(np.float32)).to(dev)
    msk = torch.tensor(VALID.astype(np.float32)).to(dev)
    m = {"cnn": Cnn, "lstm": Lstm, "transformer": Tr}[kind]().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos = d.y[tr].mean()
    lf = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)).to(dev))
    tt = torch.tensor(tr).to(dev)
    for _ in range(epochs):
        m.train()
        for b in tt[torch.randperm(len(tt), device=dev)].split(32):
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


MODELS = {
    "cross": m_cross, "logreg": m_logreg, "rf": m_rf, "mlp": m_mlp, "gbdt": m_gbdt,
    "cnn": lambda d, tr, s, c: _torch_seq("cnn", d, tr, s, c),
    "lstm": lambda d, tr, s, c: _torch_seq("lstm", d, tr, s, c),
    "transformer": lambda d, tr, s, c: _torch_seq("transformer", d, tr, s, c),
}
DETERMINISTIC = {"cross"}


# ------------------------------------------------------------ evaluation
def build_scores(d, model, folds, seed, cols):
    """Per-fold training; returns RM (N,T), fold ids, and the per-fold models' scores."""
    RM = np.zeros((d.N, d.T), np.float32)
    fold = np.full(d.N, -1, np.int8)
    for k, (name, tr, te) in enumerate(folds):
        globals()["CUR_FOLD"] = k
        P = MODELS[model](d, tr, seed, cols)
        r = rmx(conf(P), d.L)
        RM[te] = r[te]; fold[te] = k
    return RM, fold


def inner_scores(d, model, folds, seed, cols, k):
    """Strict nested calibration: score fold j with a model that saw neither j nor k."""
    RMc = np.zeros((d.N, d.T), np.float32)
    cal = []
    for j, (nj, trj, tej) in enumerate(folds):
        if j == k:
            continue
        tr = np.array(sorted(set(folds[k][1]).intersection(set(trj))), int)
        if len(tr) == 0:
            continue
        globals()["CUR_FOLD"] = k
        P = MODELS[model](d, tr, seed, cols)
        r = rmx(conf(P), d.L)
        RMc[tej] = r[tej]
        cal.extend(list(tej))
    return RMc, np.array(sorted(set(cal)), int)


def evaluate(d, model, folds, seed, cols, budgets, tau_mode="oof"):
    RM, fold = build_scores(d, model, folds, seed, cols)
    peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
    tested = np.where(fold >= 0)[0]
    rows, arms = [], []
    for g in budgets:
        dm, hits, fps, lat, fam = [], [], [], [], collections.defaultdict(list)
        for k, (name, tr, te) in enumerate(folds):
            if tau_mode == "strict":
                RMc, cal = inner_scores(d, model, folds, seed, cols, k)
                peak_c = np.array([RMc[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
                tau = pick_tau(d, RMc, peak_c, cal, g)
            else:
                cal = np.array([i for i in tested if fold[i] != k], int)
                tau = pick_tau(d, RM, peak, cal, g)
            if tau is None:
                continue
            for i in te:
                j = tix(RM, d.L, i, tau)
                if d.y[i] == 1:
                    dm.append(dmg(d, i, j)); hits.append(float(j >= 0))
                    fam[d.fam[i]].append(float(j >= 0))
                    if j >= 0:
                        lat.append(j * d.W)
                else:
                    fps.append(float(j >= 0))
                arms.append((d.rid[i], d.app[i], int(d.y[i]), g,
                             j * d.W if j >= 0 else ""))
        if not dm:
            continue
        rows.append(dict(model=model, seed=seed, budget=g, tau_mode=tau_mode,
                         n_test=len(tested),
                         auc=auc_exec(peak, d.y, tested),
                         detect=float(np.mean(hits)),
                         fp_real=float(np.mean(fps)) if fps else float("nan"),
                         dmg_mean=float(np.mean(dm)),
                         dmg_med=float(np.median(dm)),
                         lat_med=float(np.median(lat)) if lat else float("nan"),
                         per_family=json.dumps({k_: round(float(np.mean(v)), 4)
                                                for k_, v in sorted(fam.items())})))
    return RM, fold, rows, arms


# ------------------------------------------------------------------ main
def run(a):
    d = Data(a.npz)
    print(d.summary(), flush=True)
    cols = list(range(d.KF)) if a.cols == "all" else [int(c) for c in a.cols.split(",")]
    os.makedirs(a.out_dir, exist_ok=True)
    res_path = os.path.join(a.out_dir, "results.csv")
    new = not os.path.exists(res_path)
    fres = open(res_path, "a", newline="")
    import csv as _csv
    wr = None

    for proto in a.protocols:
        for model in a.models:
            seeds = [0] if model in DETERMINISTIC else list(range(a.seeds))
            for seed in seeds:
                t0 = time.time()
                folds = make_folds(d, proto, seed, a.mix_train, a.mix_test)
                if not folds:
                    print(f"  skip {model}/{proto}: no folds", flush=True)
                    continue
                RM, fold, rows, arms = evaluate(d, model, folds, seed, cols,
                                                a.budgets, a.tau_mode)
                np.savez_compressed(
                    os.path.join(a.out_dir, f"{model}_{proto}_seed{seed}.npz"),
                    RM=RM, fold=fold, rid=d.rid, app=d.app, coh=d.coh, y=d.y, L=d.L)
                with open(os.path.join(a.out_dir,
                                       f"arm_{model}_{proto}_seed{seed}.csv"),
                          "w", newline="") as fa:
                    w2 = _csv.writer(fa)
                    w2.writerow(["rid", "app", "y", "budget", "arm_time_s"])
                    w2.writerows(arms)
                for r in rows:
                    r["protocol"] = proto
                    if wr is None:
                        wr = _csv.DictWriter(fres, fieldnames=list(r.keys()))
                        if new:
                            wr.writeheader()
                    wr.writerow(r)
                fres.flush()
                if rows:
                    r0 = [r for r in rows if abs(r["budget"] - a.main_budget) < 1e-9]
                    r0 = r0[0] if r0 else rows[0]
                    print(f"  {model:11s} {proto:7s} seed{seed} "
                          f"AUC={r0['auc']:.3f} det={r0['detect']:.2f} "
                          f"fp={r0['fp_real']:.3f} MB={r0['dmg_mean']:.1f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    fres.close()
    print(f"\nwrote {res_path} and per-run scores in {a.out_dir}/")


# -------------------------------------------------------------- selftest
def _selftest():
    """Synthetic data with the same schema; checks folds, leakage and metrics."""
    rng = np.random.default_rng(0)
    tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_selftest.npz")
    T, KF = 60, 24
    apps, cohs, ys = [], [], []
    for coh, progs in [("orig-i3", RAN + BEN), ("var-i3", [f"Conti_{i:02d}" for i in range(1, 8)]),
                       ("cel-2133", RAN + BEN), ("mix-i3", ["Conti+Firefox", "REvil+Firefox"])]:
        for p in progs:
            for _ in range(4):
                apps.append(p); cohs.append(coh)
                ys.append(1 if Data.family(p) in RAN or "+" in p and Data.family(p) in RAN else 0)
    apps = np.array(apps); cohs = np.array(cohs)
    ys = np.array([1 if Data.family(a.split("+")[0]) in RAN else 0 for a in apps])
    N = len(apps)
    X = rng.normal(size=(N, T, KF)).astype(np.float32)
    X[ys == 1, T // 3:, 22:] += 2.0                  # cross-stream signal
    D = rng.integers(0, 50, size=(N, T))
    L = np.full(N, T)
    np.savez(tmp, X=X, D=D, L=L, y=ys, app=apps, coh=cohs,
             rid=np.array([f"r{i}" for i in range(N)]), W=0.5)

    d = Data([tmp])
    ok = True
    for proto in ["fam", "famvar", "hw", "hwonly", "rand", "mix"]:
        folds = make_folds(d, proto, 0)
        assert folds, proto
        for name, tr, te in folds:
            overlap = set(tr) & set(te)
            fam_tr = {d.fam[i] for i in tr}
            fam_te = {d.fam[i] for i in te if d.y[i] == 1}
            leak = overlap or (proto in ("fam", "famvar", "hw") and (fam_tr & fam_te))
            ok &= not leak
            print(f"  {'ok ' if not leak else 'FAIL'} {proto:7s} {name:28s} "
                  f"train={len(tr):3d} test={len(te):3d} leak={bool(leak)}")
    d2 = Data([tmp])
    _, _, rows, arms = evaluate(d2, "mlp", make_folds(d2, "fam", 0), 0,
                                list(range(24)), [0.05], "oof")
    print(f"  mlp/fam rows={len(rows)} auc={rows[0]['auc']:.3f} "
          f"detect={rows[0]['detect']:.2f} arms={len(arms)}")
    ok &= len(rows) == 1 and 0.0 <= rows[0]["auc"] <= 1.0
    _, _, rows_s, _ = evaluate(d2, "logreg", make_folds(d2, "fam", 0), 0,
                               list(range(24)), [0.05], "strict")
    print(f"  logreg/fam strict rows={len(rows_s)} "
          f"auc={rows_s[0]['auc']:.3f} MB={rows_s[0]['dmg_mean']:.1f}")
    ok &= len(rows_s) == 1
    os.remove(tmp)
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", default=["ransmap_ext.npz"])
    ap.add_argument("--models", nargs="+", default=["cnn", "mlp", "rf", "cross"])
    ap.add_argument("--protocols", nargs="+", default=["fam"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    ap.add_argument("--main-budget", type=float, default=0.05)
    ap.add_argument("--tau-mode", default="oof", choices=["oof", "strict"])
    ap.add_argument("--cols", default="all")
    ap.add_argument("--mix-train", default="Conti")
    ap.add_argument("--mix-test", default="REvil")
    ap.add_argument("--out-dir", default="results/all")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(_selftest() if a.selftest else run(a))
