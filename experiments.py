"""Runs the STAT 243 experiments. Usage: python experiments.py [name ...]
Names: optim arch init features precision qsweep final curves scale momentum same (default: all). Writes results/<name>.csv.
Model selection uses the validation period (2017-2019) only; the test period (2020+) is touched only in `final`."""
import sys, time, itertools, numpy as np, pandas as pd, torch
import shrinkage as S

R = S.load_returns()
TRAIN, VAL, TEST = ("2006-01-01", "2017-01-01"), ("2017-01-01", "2020-01-01"), ("2020-01-01", "2100-01-01")
W = lambda span, seed, **kw: S.make_windows(R, *span, draws=10, seed=seed, **kw)
Tr, Va = W(TRAIN, 0), W(VAL, 1)
EPOCHS = 60


def last(h):
    return h[-1]


def optim():
    rows = []
    for opt, lr in itertools.product(["SGD", "Momentum", "RMSprop", "Adam"], [1e-4, 1e-3, 1e-2, 1e-1, 1.0]):
        _, h = S.train(Tr, Va, opt=opt, lr=lr, epochs=EPOCHS)
        rows += [dict(opt=opt, lr=lr, **r) for r in h]
        print(opt, lr, h[-1], flush=True)
    return pd.DataFrame(rows)


def arch():
    rows = []
    for width, depth in itertools.product([4, 16, 64], [1, 2, 4]):
        _, h = S.train(Tr, Va, width=width, depth=depth, epochs=EPOCHS)
        rows.append(dict(width=width, depth=depth, **last(h)))
    return pd.DataFrame(rows)


def init():
    rows = []
    for zero_init, seed in itertools.product([True, False], range(5)):
        _, h = S.train(Tr, Va, zero_init=zero_init, seed=seed, epochs=EPOCHS)
        rows += [dict(zero_init=zero_init, seed=seed, **r) for r in h]
    return pd.DataFrame(rows)


def features():
    rows = []
    for feat, lr in itertools.product(["log", "raw"], [1e-3, 1e-2]):
        _, h = S.train(Tr, Va, features=feat, lr=lr, epochs=EPOCHS)
        rows.append(dict(features=feat, lr=lr, **last(h)))
    return pd.DataFrame(rows)


def precision():
    rows = []
    for dt, seed in itertools.product([torch.float32, torch.float64], range(3)):
        t0 = time.perf_counter()
        net, h = S.train(Tr, Va, dtype=dt, seed=seed, zero_init=False, epochs=EPOCHS)
        rows.append(dict(dtype=str(dt).split(".")[1], seed=seed, seconds=time.perf_counter() - t0, **last(h)))
    return pd.DataFrame(rows)


def qsweep():
    """Out-of-sample vol vs q = N/T with N = 100 stocks: sample covariance (pseudo-inverse for N > T),
    the two Ledoit-Wolf estimators, and the learned net retrained at each q."""
    rows = []
    for T in [50, 63, 80, 90, 100, 110, 126, 160, 252, 504]:
        tr = S.make_windows(R, *TRAIN, T=T, N=100, draws=3, seed=0)
        va = S.make_windows(R, *VAL, T=T, N=100, draws=3, seed=1)
        res = S.evaluate_baselines(va)
        net, _ = S.train(tr, va, epochs=EPOCHS)
        res["learned"] = S.learned_vol(net, va)
        rows.append(dict(T=T, N=100, q=100 / T, **res))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def final():
    """Best validation setting, 5 seeds, evaluated once on the 2020+ test period.
    Also reports, per test rebalance date, the learned vs LW-nonlinear realized variance."""
    Te = W(TEST, 2)
    rows, per_window = [], []
    base_r = S.port_returns(S.inv(Te["base"]["lw_nonlinear"]), Te["b"], Te["F"])
    for seed in range(5):
        net, _ = S.train(Tr, Va, seed=seed, epochs=EPOCHS)
        with torch.no_grad():
            Wt = S.to_t(Te)
            r = S.port_returns(torch.exp(-net(Wt["lam"], Te["q"])), Wt["b"], Wt["F"]).numpy()
        rows.append(dict(seed=seed, split="test", learned=S.ann_vol(r), val_learned=S.learned_vol(net, Va)))
        per_window.append((r ** 2).mean(1))
    rows.append(dict(seed=-1, split="test", **S.evaluate_baselines(Te)))
    rows.append(dict(seed=-1, split="val", **S.evaluate_baselines(Va)))
    df = pd.DataFrame(rows)
    pw = pd.DataFrame(dict(date=Te["dates"], learned=np.mean(per_window, 0), lw_nonlinear=(base_r ** 2).mean(1)))
    pw.to_csv("results/final_windows.csv", index=False)
    return df


LR_FINE = [10 ** (k / 2) for k in range(-8, 7)]  # 1e-4 ... 1e3, half-decade steps
BEST = {"SGD": 1.0, "Momentum": 1.0, "RMSprop": 1e-3, "Adam": 1e-3}  # best validation lr from optim.csv


def curves():
    """Train/val vol every 2 epochs, each optimizer at its best lr, 3 seeds."""
    rows = []
    for opt, seed in itertools.product(BEST, range(3)):
        _, h = S.train(Tr, Va, opt=opt, lr=BEST[opt], seed=seed, epochs=EPOCHS, log_every=2)
        rows += [dict(opt=opt, lr=BEST[opt], seed=seed, **r) for r in h]
    return pd.DataFrame(rows)


def scale():
    """Multiply the loss by c. Prediction: SGD/Momentum best lr moves by 1/c, Adam's does not."""
    rows = []
    for opt, c, lr in itertools.product(["SGD", "Momentum", "Adam"], [0.01, 1.0, 100.0], LR_FINE):
        _, h = S.train(Tr, Va, opt=opt, lr=lr, loss_scale=c, epochs=EPOCHS)
        rows.append(dict(opt=opt, c=c, lr=lr, **last(h)))
        print("scale", opt, c, lr, rows[-1]["val_vol"], flush=True)
    return pd.DataFrame(rows)


def momentum():
    """SGD vs heavy-ball momentum (beta = 0.9) on a fine lr grid, 3 seeds. Prediction: momentum = SGD with 10x the lr."""
    rows = []
    for opt, lr, seed in itertools.product(["SGD", "Momentum"], LR_FINE, range(3)):
        _, h = S.train(Tr, Va, opt=opt, lr=lr, seed=seed, epochs=EPOCHS)
        rows.append(dict(opt=opt, lr=lr, seed=seed, **last(h)))
    return pd.DataFrame(rows)


def same():
    """Do different sizes, seeds and inits learn the same eigenvalue map, or only reach the same score?
    Compares each net's log-eigenvalue shape on validation windows with the 32x2 seed-0 net (GMV ignores scale)."""
    lam = torch.tensor(Va["lam"])
    shape = lambda ld: ld - ld.mean(1, keepdims=True)
    configs = [((4, 1), 0, True), ((32, 2), 0, True), ((64, 4), 0, True), ((32, 2), 1, True),
               ((32, 2), 2, True), ((32, 2), 0, False), ((32, 2), 1, False)]
    maps, rows = {}, []
    for (w, d), seed, zi in configs:
        net, h = S.train(Tr, Va, width=w, depth=d, seed=seed, zero_init=zi, epochs=EPOCHS)
        with torch.no_grad():
            maps[(w, d, seed, zi)] = shape(net(lam, Va["q"]).numpy())
        rows.append(dict(model=f"{w}x{d} seed{seed} {'zero' if zi else 'random'} init", val_vol=h[-1]["val_vol"]))
    ref = maps[(32, 2, 0, True)]
    rms = lambda a: float(np.sqrt(np.mean((a - ref) ** 2)))
    for r, m in zip(rows, maps.values()):
        r["rms_diff_vs_ref"] = rms(m)
    rows.append(dict(model="Ledoit-Wolf nonlinear", rms_diff_vs_ref=rms(shape(np.log(Va["base"]["lw_nonlinear"])))))
    rows.append(dict(model="sample covariance", rms_diff_vs_ref=rms(shape(np.log(np.maximum(Va["lam"], 1e-12))))))
    ms = list(maps.values())
    rows.append(dict(model="max pairwise among nets",
                     rms_diff_vs_ref=max(float(np.sqrt(np.mean((a - b) ** 2))) for a, b in itertools.combinations(ms, 2))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = sys.argv[1:] or ["optim", "arch", "init", "features", "precision", "qsweep", "final", "curves", "scale", "momentum", "same"]
    for n in names:
        t0 = time.perf_counter()
        globals()[n]().to_csv(f"results/{n}.csv", index=False)
        print(f"{n}: {time.perf_counter() - t0:.0f}s", flush=True)
