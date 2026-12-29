#!/usr/bin/env python3
"""
bench_infer.py -- do chi phi suy luan tren mot cua so 24 chieu.

Bai bao dang noi "nhe" ma khong co so. Script nay tra ve:
  * ten CPU, so loi
  * thoi gian trich xuat dac trung tren mot cua so 0,5 s
  * thoi gian suy luan mot cua so cho tung kien truc
  * so cua so xu ly duoc moi giay tren mot loi

Mo hinh duoc khop tren mot phan du lieu that de kich thuoc (so cay, so tham so)
dung nhu khi trien khai; day la yeu to quyet dinh thoi gian suy luan.

USAGE
  python bench_infer.py --npz ransmap_ext3.npz --reps 2000
"""

import argparse, json, os, platform, subprocess, sys, time
import numpy as np


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "khong xac dinh"


def timeit(fn, reps, warm=50):
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="ransmap_ext3.npz")
    ap.add_argument("--cols", type=int, default=24)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--fit-windows", type=int, default=40000,
                    help="so cua so dung de khop mo hinh (anh huong kich thuoc)")
    ap.add_argument("--cfg", default="results/best_cfg5.json")
    a = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"CPU       : {cpu_name()}")
    print(f"So loi    : {os.cpu_count()}")
    print(f"Luong OMP : {os.environ.get('OMP_NUM_THREADS')}")
    print(f"Python    : {platform.python_version()}\n")

    z = np.load(a.npz, allow_pickle=True)
    X, y, L = z["X"], z["y"], z["L"]
    C = a.cols

    # collect valid windows
    xs, ys = [], []
    for i in range(len(y)):
        n = int(L[i])
        xs.append(X[i, :n, :C]); ys.append(np.full(n, int(y[i])))
    Xw = np.concatenate(xs, 0).astype(np.float32)
    yw = np.concatenate(ys, 0)
    idx = np.random.default_rng(0).permutation(len(Xw))[:a.fit_windows]
    Xf, yf = Xw[idx], yw[idx]
    one = Xw[:1].copy()
    BATCH = 480                       # mot lan chay = 480 cua so
    print(f"tong {len(Xw)} cua so, khop tren {len(Xf)}\n")

    rows = []

    # ---------------- sklearn ----------------
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xf)
    Xs, ones = sc.transform(Xf), sc.transform(one)
    batch = sc.transform(Xw[:BATCH])

    for name, mk in [
        ("logreg", lambda: LogisticRegression(max_iter=1000)),
        ("mlp",    lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60)),
        ("gbdt",   lambda: HistGradientBoostingClassifier(max_iter=200)),
        ("rf",     lambda: RandomForestClassifier(n_estimators=300, n_jobs=1)),
    ]:
        t0 = time.perf_counter()
        m = mk().fit(Xs, yf)
        fit_s = time.perf_counter() - t0
        dt = timeit(lambda: m.predict_proba(ones), a.reps)
        dtb = timeit(lambda: m.predict_proba(batch), max(a.reps // 20, 20)) / BATCH
        size = ""
        if hasattr(m, "estimators_"):
            size = f"{len(m.estimators_)} cay"
        rows.append((name, dt, dtb, size))
        print(f"  {name:12s} {dt*1e6:8.1f} us (tung cua so)  "
              f"{dtb*1e6:7.1f} us (theo lo {BATCH})   khop {fit_s:5.1f}s {size}")

    # ---------------- torch ----------------
    try:
        import torch
        import torch.nn as nn
        torch.set_num_threads(1)
        cfg = {}
        if os.path.exists(a.cfg):
            cfg = json.load(open(a.cfg))

        def dims(kind, default_d=32, default_l=2):
            for k, v in cfg.items():
                if k.startswith(kind + "|"):
                    return int(v.get("d", default_d)), int(v.get("l", default_l))
            return default_d, default_l

        T = 480
        seq = torch.randn(1, T, C)

        class CNN(nn.Module):
            def __init__(s, d, l):
                super().__init__()
                s.c = nn.ModuleList([nn.Conv1d(C if i == 0 else d, d, 5, padding=4)
                                     for i in range(l)])
                s.o = nn.Linear(d, 1)
            def forward(s, x):
                h = x.transpose(1, 2)
                for c in s.c:
                    h = torch.relu(c(h)[..., :x.shape[1]])
                return s.o(h.transpose(1, 2)).squeeze(-1)

        class LSTM(nn.Module):
            def __init__(s, d, l):
                super().__init__()
                s.r = nn.LSTM(C, d, l, batch_first=True)
                s.o = nn.Linear(d, 1)
            def forward(s, x):
                return s.o(s.r(x)[0]).squeeze(-1)

        class TRF(nn.Module):
            def __init__(s, d, l):
                super().__init__()
                s.i = nn.Linear(C, d)
                enc = nn.TransformerEncoderLayer(d, 4, d * 2, batch_first=True)
                s.e = nn.TransformerEncoder(enc, l)
                s.o = nn.Linear(d, 1)
            def forward(s, x):
                return s.o(s.e(s.i(x))).squeeze(-1)

        for name, cls in [("cnn", CNN), ("lstm", LSTM), ("transformer", TRF)]:
            d_, l_ = dims(name)
            m = cls(d_, l_).eval()
            npar = sum(p.numel() for p in m.parameters())
            with torch.no_grad():
                dt_seq = timeit(lambda: m(seq), max(a.reps // 40, 20))
            dt = dt_seq / T
            rows.append((name, dt, dt, f"{npar} tham so, d={d_} l={l_}"))
            print(f"  {name:12s} {dt*1e6:8.1f} us (theo lo, ca chuoi {T} cua so "
                  f"= {dt_seq*1e3:6.1f} ms, {npar} tham so)")
    except ImportError:
        print("  (khong co torch, bo qua mo hinh chuoi)")

    print("\n" + "=" * 66)
    print(f"{'mo hinh':12s} {'us tung cs':>11s} {'us theo lo':>11s} "
          f"{'cs/giay':>10s} {'so may*':>9s}")
    print("=" * 66)
    for name, dt, dtb, _ in rows:
        wps = 1.0 / dtb
        print(f"{name:12s} {dt*1e6:11.1f} {dtb*1e6:11.1f} {wps:10.0f} {wps*0.5:9.0f}")
    print("\n* mot may sinh 2 cua so moi giay (cua so 0,5 s), nen so may theo doi")
    print("  duoc tren mot loi = (cua so/giay) / 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
