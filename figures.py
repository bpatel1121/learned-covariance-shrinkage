"""Makes every figure in figures/ from results/*.csv and prints the numbers quoted in report.tex.
Usage: python figures.py   (after python experiments.py)"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import shrinkage as S

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
rd = lambda n: pd.read_csv(f"results/{n}.csv")
save = lambda name: (plt.tight_layout(), plt.savefig(f"figures/{name}.png", dpi=200), plt.close())
pct = lambda x: f"{100 * x:.2f}%"

# ---- main table + bootstrap ----
f = rd("final")
te, va = f[(f.seed == -1) & (f.split == "test")].iloc[0], f[(f.seed == -1) & (f.split == "val")].iloc[0]
lt = f[f.seed >= 0]
print("== main table (val, test)")
for k in ["sample", "equal_weight", "lw_linear", "lw_nonlinear"]:
    print(f"{k:14s} {pct(va[k])} {pct(te[k])}")
print(f"{'learned':14s} {pct(lt.val_learned.mean())} {pct(lt.learned.mean())}  (test range {pct(lt.learned.min())} to {pct(lt.learned.max())})")
pw = rd("final_windows").groupby("date")[["learned", "lw_nonlinear"]].mean()
ratio = np.sqrt(pw.learned.mean() / pw.lw_nonlinear.mean())
rng, n, L, boot = np.random.default_rng(0), len(pw), 6, []
for _ in range(5000):  # moving-block bootstrap over rebalance dates, 6-month blocks
    idx = np.concatenate([np.arange(s, s + L) for s in rng.integers(0, n - L + 1, n // L + 1)])[:n]
    s = pw.iloc[idx]; boot.append(np.sqrt(s.learned.mean() / s.lw_nonlinear.mean()))
print(f"vol ratio learned/LW-NL {ratio:.3f}, 95% CI {np.percentile(boot, 2.5):.3f} to {np.percentile(boot, 97.5):.3f}, "
      f"learned better on {100 * (pw.learned < pw.lw_nonlinear).mean():.0f}% of {n} dates")

# ---- optimizer x learning rate ----
o = rd("optim"); o = o[o.epoch == o.epoch.max()]
fig, ax = plt.subplots(figsize=(5, 2.6))
for opt, g in o.groupby("opt"):
    ax.plot(g.lr, 100 * g.val_vol, "o-", ms=3, label=opt)
ax.axhline(100 * va["sample"], ls=":", c="gray", label="sample cov (start)")
ax.axhline(100 * va["lw_nonlinear"], ls="--", c="gray", label="Ledoit-Wolf NL")
ax.set_xscale("log"); ax.set_xlabel("learning rate"); ax.set_ylabel("validation vol (%)"); ax.legend(frameon=False, fontsize=7)
save("optimizer_lr")

# ---- training curves ----
c = rd("curves")
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharex=True)
for opt, g in c.groupby("opt", sort=False):
    m = g.groupby("epoch")
    lab = f"{opt} (lr={g.lr.iloc[0]:g})"
    for a, col in zip(ax, ["train_vol", "val_vol"]):
        mu, sd = 100 * m[col].mean(), 100 * m[col].std()
        a.plot(mu.index, mu, label=lab); a.fill_between(mu.index, mu - sd, mu + sd, alpha=0.2)
for a, t in zip(ax, ["training", "validation"]):
    a.set_xlabel("epoch"); a.set_ylabel(f"{t} vol (%)")
ax[1].axhline(100 * va["lw_nonlinear"], ls="--", c="gray"); ax[0].legend(frameon=False, fontsize=7)
save("curves")
print("== curves (mean over 3 seeds)\n", c[c.epoch.isin([2, 10, 30, 60])].groupby(["opt", "epoch"]).val_vol.mean().unstack(0).round(4))

# ---- loss-scale test ----
sc = rd("scale")
fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.5), sharey=True)
for a, (opt, xlab) in zip(ax, [("SGD", r"$\alpha \cdot c$"), ("Momentum", r"$\alpha \cdot c$"), ("Adam", r"$\alpha$")]):
    for cc, g in sc[sc.opt == opt].groupby("c"):
        x = g.lr * cc if opt != "Adam" else g.lr
        a.plot(x, 100 * g.val_vol, "o-", ms=3, label=f"c = {cc:g}")
    a.set_xscale("log"); a.set_title(opt); a.set_xlabel(xlab)
ax[0].set_ylabel("validation vol (%)"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_ylim(9.4, 11)
save("loss_scale")
print("== loss scale: best lr\n", sc.loc[sc.groupby(["opt", "c"]).val_vol.idxmin(), ["opt", "c", "lr", "val_vol"]].round(4).to_string(index=False))

# ---- momentum 10x shift ----
m = rd("momentum").groupby(["opt", "lr"]).val_vol.mean().unstack(0)
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.plot(m.index, 100 * m.SGD, "o-", ms=3, label=r"SGD at $\alpha$")
ax.plot(m.index, 100 * m.Momentum, "s-", ms=3, label=r"momentum at $\alpha$")
ax.plot(10 * m.index, 100 * m.Momentum, "x--", ms=4, label=r"momentum, plotted at $10\alpha$")
ax.set_xscale("log"); ax.set_xlabel(r"learning rate $\alpha$"); ax.set_ylabel("validation vol (%)"); ax.set_ylim(9.4, 11)
ax.legend(frameon=False, fontsize=7)
save("momentum_shift")
print("== momentum vs SGD at 10x lr\n", pd.DataFrame({"momentum@a": m.Momentum.values[:-2], "SGD@10a": m.SGD.values[2:]},
                                                      index=m.index[:-2]).round(4))

# ---- N/T sweep ----
qs = rd("qsweep")
fig, ax = plt.subplots(figsize=(5, 2.6))
for col, lab in [("sample", "sample"), ("lw_linear", "Ledoit-Wolf linear"), ("lw_nonlinear", "Ledoit-Wolf nonlinear"),
                 ("learned", "learned"), ("equal_weight", "equal weight")]:
    ax.plot(qs.q, 100 * qs[col], "o-", ms=3, label=lab)
ax.axvline(1, ls="--", c="gray"); ax.set_yscale("log"); ax.set_xlabel("q = N / T"); ax.set_ylabel("validation vol (%)")
ax.legend(frameon=False, fontsize=7)
save("q_sweep")
print("== q sweep\n", qs.round(4).to_string(index=False))

# ---- learned eigenvalue map (trains one model, ~5 s) ----
R = S.load_returns()
Tr = S.make_windows(R, "2006-01-01", "2017-01-01", draws=10, seed=0)
Va = S.make_windows(R, "2017-01-01", "2020-01-01", draws=10, seed=1)
net, _ = S.train(Tr, Va, epochs=60, seed=0)
k = len(Va["lam"]) // 2
lam = Va["lam"][k]
with torch.no_grad():
    d = torch.exp(net(torch.tensor(lam[None]), Va["q"]))[0].numpy()
fig, ax = plt.subplots(figsize=(5, 2.6))
for y, lab, st in [(lam, "sample", "o"), (Va["base"]["lw_linear"][k], "Ledoit-Wolf linear", "s"),
                   (Va["base"]["lw_nonlinear"][k], "Ledoit-Wolf nonlinear", "^"), (d, "learned", "D")]:
    ax.plot(lam / lam.mean(), y / lam.mean(), st, ms=3, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample eigenvalue / mean"); ax.set_ylabel("cleaned eigenvalue / mean")
ax.legend(frameon=False, fontsize=7)
save("eigenvalue_map")

# ---- other experiments (numbers only) ----
a, i, fe, p = rd("arch"), rd("init"), rd("features"), rd("precision")
i = i[i.epoch == i.epoch.max()]
print("== arch val vol range", pct(a.val_vol.min()), pct(a.val_vol.max()))
print("== init zero", pct(i[i.zero_init].val_vol.min()), pct(i[i.zero_init].val_vol.max()),
      "random", pct(i[~i.zero_init].val_vol.min()), pct(i[~i.zero_init].val_vol.max()))
print("== features\n", fe[["features", "lr", "val_vol"]].round(4).to_string(index=False))
print("== precision\n", p.groupby("dtype")[["seconds", "val_vol"]].mean().round(4))
