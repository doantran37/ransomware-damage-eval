#!/usr/bin/env python3
"""
analyze_all.py -- turn the score files written by exp_all.py into the tables
the paper needs: per-model summary, paired tests against a reference model,
per-family detection, and cluster-bootstrap confidence intervals.

Damage is recomputed per execution from the stored RM, so the paired tests use
the execution as the pairing unit (n = number of ransomware test executions),
which is what Section 3.8 of the manuscript promises.

USAGE
  python analyze_all.py --dir results/batch1 --npz ransmap_ext.npz \
      --budget 0.05 --ref cnn --out results/batch1/summary.csv
  python analyze_all.py --selftest
"""

import argparse, collections, glob, os, re, sys
import numpy as np
from scipy.stats import wilcoxon

from exp_all import Data, tix, dmg, pick_tau, auc_exec


def per_run(d, RM, fold, budget):
    """Recompute tau per fold (oof) and return per-run damage / hit / fp."""
    peak = np.array([RM[i, max(int(d.L[i]) - 1, 0)] for i in range(d.N)])
    tested = np.where(fold >= 0)[0]
    dmg_i, hit_i, fp_i = {}, {}, {}
    for k in sorted(set(fold[tested].tolist())):
        te = [i for i in tested if fold[i] == k]
        cal = np.array([i for i in tested if fold[i] != k], int)
        tau = pick_tau(d, RM, peak, cal, budget)
        if tau is None:
            continue
        for i in te:
            j = tix(RM, d.L, i, tau)
            if d.y[i] == 1:
                dmg_i[i] = dmg(d, i, j); hit_i[i] = float(j >= 0)
            else:
                fp_i[i] = float(j >= 0)
    return dmg_i, hit_i, fp_i, peak, tested


def cluster_boot(d, values, idx, n=2000, seed=0):
    """Resample families, then executions within family."""
    rng = np.random.default_rng(seed)
    byfam = collections.defaultdict(list)
    for i in idx:
        byfam[d.fam[i]].append(values[i])
    fams = list(byfam)
    if not fams:
        return (np.nan, np.nan)
    out = []
    for _ in range(n):
        picked = rng.choice(len(fams), len(fams), replace=True)
        vals = []
        for f in picked:
            v = byfam[fams[f]]
            vals.extend(rng.choice(v, len(v), replace=True))
        out.append(np.mean(vals))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def rank_biserial(a, b):
    """positive => a (reference) has LOWER damage than b."""
    diff = np.asarray(b) - np.asarray(a)
    diff = diff[diff != 0]
    if not len(diff):
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(diff))
    return float((r[diff > 0].sum() - r[diff < 0].sum()) / r.sum())


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def analyse(a):
    d = Data([a.npz])
    files = sorted(glob.glob(os.path.join(a.dir, "*_seed*.npz")))
    if not files:
        print(f"no score files in {a.dir}"); return 1
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    aucs = collections.defaultdict(list)
    fps = collections.defaultdict(list)
    dets = collections.defaultdict(list)
    fam_hit = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in files:
        m = re.match(r"(.+)_(fam|famvar|hw|hwonly|rand|mix)_seed(\d+)\.npz$",
                     os.path.basename(f))
        if not m:
            continue
        model, proto, seed = m.group(1), m.group(2), int(m.group(3))
        if a.protocol and proto != a.protocol:
            continue
        z = np.load(f, allow_pickle=True)
        RM, fold = z["RM"], z["fold"]
        dmg_i, hit_i, fp_i, peak, tested = per_run(d, RM, fold, a.budget)
        key = (proto, model)
        for i, v in dmg_i.items():
            acc[key][i].append(v)
        for i, v in hit_i.items():
            fam_hit[key][d.fam[i]].append(v)
        aucs[key].append(auc_exec(peak, d.y, tested))
        dets[key].append(np.mean(list(hit_i.values())) if hit_i else np.nan)
        fps[key].append(np.mean(list(fp_i.values())) if fp_i else np.nan)

    rows = []
    for key in sorted(acc):
        proto, model = key
        runs = sorted(acc[key])
        mean_per_run = {i: float(np.mean(acc[key][i])) for i in runs}
        vals = np.array([mean_per_run[i] for i in runs])
        lo, hi = cluster_boot(d, mean_per_run, runs, a.boot)
        rows.append(dict(protocol=proto, model=model, seeds=len(aucs[key]),
                         n_runs=len(runs),
                         auc=np.mean(aucs[key]), auc_sd=np.std(aucs[key], ddof=1)
                         if len(aucs[key]) > 1 else 0.0,
                         detect=np.nanmean(dets[key]), fp=np.nanmean(fps[key]),
                         dmg_mean=vals.mean(), dmg_med=float(np.median(vals)),
                         dmg_lo=lo, dmg_hi=hi,
                         _runs=mean_per_run))

    ref_rows = {r["protocol"]: r for r in rows if r["model"] == a.ref}
    pv, pairs = [], []
    for r in rows:
        ref = ref_rows.get(r["protocol"])
        if ref is None or r["model"] == a.ref:
            r["p"] = np.nan; r["r"] = np.nan
            continue
        common = sorted(set(ref["_runs"]) & set(r["_runs"]))
        x = [ref["_runs"][i] for i in common]
        y = [r["_runs"][i] for i in common]
        if len(common) < 5 or np.allclose(x, y):
            r["p"] = np.nan; r["r"] = np.nan
            continue
        stat, p = wilcoxon(x, y)
        r["p_raw"] = p; r["r"] = rank_biserial(x, y); r["n_pair"] = len(common)
        pv.append(p); pairs.append(r)
    if pv:
        for r, p in zip(pairs, holm(np.array(pv))):
            r["p"] = p

    hdr = (f"{'proto':8s} {'model':12s} {'n':>3s} {'AUC':>13s} {'det':>5s} "
           f"{'fp':>5s} {'MB mean':>8s} {'95% CI':>17s} {'MB med':>7s} "
           f"{'p(Holm)':>9s} {'r':>6s}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        ci = f"[{r['dmg_lo']:.0f}, {r['dmg_hi']:.0f}]"
        p = "" if np.isnan(r.get("p", np.nan)) else f"{r['p']:.2e}"
        rr = "" if np.isnan(r.get("r", np.nan)) else f"{r['r']:+.2f}"
        print(f"{r['protocol']:8s} {r['model']:12s} {r['n_runs']:3d} "
              f"{r['auc']:.3f}+-{r['auc_sd']:.3f} {r['detect']:5.2f} {r['fp']:5.3f} "
              f"{r['dmg_mean']:8.1f} {ci:>17s} {r['dmg_med']:7.1f} {p:>9s} {rr:>6s}")

    if a.per_family:
        print("\nper-family detection rate")
        fams = sorted({f for k in fam_hit for f in fam_hit[k]})
        print(f"{'proto':8s} {'model':12s} " + " ".join(f"{f:>9s}" for f in fams))
        for key in sorted(fam_hit):
            cells = " ".join(f"{np.mean(fam_hit[key].get(f, [np.nan])):9.2f}"
                             for f in fams)
            print(f"{key[0]:8s} {key[1]:12s} " + cells)

    if a.out:
        import csv
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "_runs"])
            w.writeheader()
            for r in rows:
                w.writerow({k: v for k, v in r.items() if k != "_runs"})
        print(f"\nwrote {a.out}")
    return 0


def _selftest():
    """Checks holm() and rank_biserial() against hand-computed values."""
    ok = True
    adj = holm(np.array([0.01, 0.02, 0.03]))
    good = np.allclose(adj, [0.03, 0.04, 0.04], atol=1e-9)
    print(f"  {'ok ' if good else 'FAIL'} holm: {adj}")
    ok &= good
    r = rank_biserial([1, 1, 1], [2, 2, 2])
    print(f"  {'ok ' if r == 1.0 else 'FAIL'} rank_biserial all-better: {r}")
    ok &= r == 1.0
    r = rank_biserial([2, 2, 2], [1, 1, 1])
    print(f"  {'ok ' if r == -1.0 else 'FAIL'} rank_biserial all-worse: {r}")
    ok &= r == -1.0
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/batch1")
    ap.add_argument("--npz", default="ransmap_ext.npz")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--ref", default="cnn")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--per-family", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(_selftest() if a.selftest else analyse(a))
