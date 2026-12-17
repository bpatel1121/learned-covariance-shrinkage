"""Learned nonlinear covariance shrinkage for global minimum-variance (GMV) portfolios.

Every estimator here keeps the sample eigenvectors V and only replaces the sample
eigenvalues lam with new values d. The GMV weights are then
    w = V diag(1/d) V'1 / (1' V diag(1/d) V'1),
so out-of-sample portfolio returns depend on d only through b = V'1 and F = Y V
(Y = next-period returns). We precompute (lam, b, F) once per window; training
never has to differentiate through the eigendecomposition.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.covariance import ledoit_wolf_shrinkage

ANN = 252  # trading days per year


def load_returns(path="data/stock_prices.csv"):
    px = pd.read_csv(path, index_col=0, parse_dates=True).dropna(how="all")
    return np.log(px).diff().iloc[1:].fillna(0.0)


def make_windows(R, start, end, T=252, H=21, N=50, draws=1, seed=0):
    """One window per rebalance date (every H days) in [start, end) and per random draw of N stocks.
    Returns dict of float64 arrays: lam (B,N) ascending, b (B,N), F (B,H,N), plus dates, q=N/T."""
    rng = np.random.default_rng(seed)
    A, dates = R.to_numpy(), R.index
    t_idx = [t for t in range(T, len(A) - H + 1, H) if pd.Timestamp(start) <= dates[t] < pd.Timestamp(end)]
    lam, b, F, d, base = [], [], [], [], []
    for t in t_idx:
        for _ in range(draws):
            cols = rng.choice(A.shape[1], N, replace=False) if N < A.shape[1] else np.arange(A.shape[1])
            X = A[t - T:t, cols]
            X = X - X.mean(0)
            l, V = np.linalg.eigh(X.T @ X / T)
            l = np.maximum(l, 0)
            lam.append(l); b.append(V.sum(0)); F.append(A[t:t + H, cols] @ V); d.append(dates[t])
            base.append(baselines_from_X(X, l))
    return dict(lam=np.array(lam), b=np.array(b), F=np.array(F), dates=np.array(d), q=N / T,
                base={k: np.array([x[k] for x in base]) for k in base[0]})


def baselines_from_X(X, lam):
    """Eigenvalue maps for the baselines (same eigenvectors as the sample covariance)."""
    T, N = X.shape
    mu = lam.mean()
    rho = ledoit_wolf_shrinkage(X, assume_centered=True)
    return dict(lw_linear=(1 - rho) * lam + rho * mu, lw_nonlinear=lw_nonlinear(lam, T - 1, N))  # demeaning costs one df


def lw_nonlinear(lam, n, p):
    """Ledoit & Wolf (2020) analytical nonlinear shrinkage. lam ascending sample eigenvalues
    of a covariance with n effective observations (T - 1 after demeaning)."""
    lam = np.asarray(lam, float)
    lam_nz = lam[max(0, p - n):]
    m = len(lam_nz)
    h = n ** (-1 / 3)
    L = np.tile(lam_nz[:, None], (1, m))
    H = h * L.T
    x = (L - L.T) / H
    s5 = np.sqrt(5)
    ftilde = (3 / 4 / s5) * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Hf = (-3 / 10 / np.pi) * x + (3 / 4 / s5 / np.pi) * (1 - x ** 2 / 5) * np.log(np.abs((s5 - x) / (s5 + x)))
    edge = np.abs(x) == s5
    Hf[edge] = (-3 / 10 / np.pi) * x[edge]
    Hftilde = np.mean(Hf / H, axis=1)
    if p <= n:
        c = p / n
        return lam_nz / ((np.pi * c * lam_nz * ftilde) ** 2 + (1 - c - np.pi * c * lam_nz * Hftilde) ** 2)
    Hf0 = (1 / np.pi) * (3 / 10 / h ** 2 + 3 / 4 / s5 / h * (1 - 1 / 5 / h ** 2)
                         * np.log((1 + s5 * h) / (1 - s5 * h))) * np.mean(1 / lam_nz)
    d0 = 1 / (np.pi * (p - n) / n * Hf0)
    d1 = lam_nz / (np.pi ** 2 * lam_nz ** 2 * (ftilde ** 2 + Hftilde ** 2))
    return np.concatenate([np.full(p - n, d0), d1])


# ---------- evaluation (works on numpy or torch) ----------

def port_returns(inv_d, b, F):
    """Daily out-of-sample GMV portfolio returns (B,H) given 1/d (B,N)."""
    c = inv_d * b  # V diag(1/d) V'1 in eigen-coordinates
    w_eig = c / (c * b).sum(-1, keepdims=True)  # normalized so weights sum to 1
    return (F * w_eig[..., None, :]).sum(-1)


def ann_vol(r):
    """Annualized out-of-sample volatility pooled over all windows and days."""
    return float(np.sqrt(ANN * np.mean(np.asarray(r) ** 2)))


def inv(d, tol=1e-10):
    """1/d with zero eigenvalues mapped to 0 (pseudo-inverse, the min-norm choice when N > T)."""
    d = np.asarray(d, float)
    out = np.zeros_like(d)
    m = d > tol * d.max(-1, keepdims=True)
    out[m] = 1 / d[m]
    return out


def evaluate_baselines(W):
    """Annualized out-of-sample vol of each baseline on window set W."""
    res = {name: ann_vol(port_returns(inv(W["base"][name] if name != "sample" else W["lam"]), W["b"], W["F"]))
           for name in ["sample", "lw_linear", "lw_nonlinear"]}
    N = W["b"].shape[1]
    # equal weight in eigen-coordinates: w = 1/N in stock space -> V'w = b/N
    res["equal_weight"] = ann_vol((W["F"] * (W["b"] / N)[:, None, :]).sum(-1))
    return res


# ---------- the learned estimator ----------

class EigNet(nn.Module):
    """Maps each sample eigenvalue to a cleaned one: log d_i = log lam_i + f(features_i).
    Features: log(lam_i / mean lam), rank i/N, q = N/T, log(lam_max / mean lam).
    zero_init=True makes f = 0 at the start, i.e. training starts from the sample covariance."""

    def __init__(self, width=32, depth=2, zero_init=True, features="log"):
        super().__init__()
        layers, d_in = [], 4
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.f, self.features = nn.Sequential(*layers), features
        if zero_init:
            nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, lam, q):
        mu = lam.mean(-1, keepdims=True)
        lam_c = torch.clamp(lam, min=1e-6 * mu)  # zero eigenvalues when N > T
        B, N = lam.shape
        rank = torch.linspace(0, 1, N, dtype=lam.dtype, device=lam.device).expand(B, N)
        rel = lam_c / mu if self.features == "raw" else torch.log(lam_c / mu)
        top = torch.log(lam_c[:, -1:] / mu).expand(B, N)
        x = torch.stack([rel, rank, torch.full_like(rel, q), top], -1)
        return torch.log(lam_c) + self.f(x).squeeze(-1)  # log d


def to_t(W, dtype=torch.float64):
    return {k: torch.tensor(W[k], dtype=dtype) for k in ["lam", "b", "F"]}


def loss_fn(net, Wt, q):
    log_d = net(Wt["lam"], q)
    r = port_returns(torch.exp(-log_d), Wt["b"], Wt["F"])
    return (r ** 2).mean()  # mean realized variance = what GMV tries to minimize


def train(train_W, val_W, opt="Adam", lr=1e-3, epochs=300, bs=128, seed=0, dtype=torch.float64,
          log_every=10, loss_scale=1.0, **net_kw):
    """Minibatch training on windows; returns (net, history of annualized train/val vol)."""
    torch.manual_seed(seed)
    net = EigNet(**net_kw).to(dtype)
    Tr, Va = to_t(train_W, dtype), to_t(val_W, dtype)
    o = {"SGD": lambda p: torch.optim.SGD(p, lr=lr),
         "Momentum": lambda p: torch.optim.SGD(p, lr=lr, momentum=0.9),
         "RMSprop": lambda p: torch.optim.RMSprop(p, lr=lr),
         "Adam": lambda p: torch.optim.Adam(p, lr=lr)}[opt](net.parameters())
    # rescale returns so the loss is O(1): annualized variance units
    scale = np.sqrt(ANN)
    Tr = {**Tr, "F": Tr["F"] * scale}; Va = {**Va, "F": Va["F"] * scale}
    n, hist = len(Tr["lam"]), []
    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = loss_fn(net, {k: v[idx] for k, v in Tr.items()}, train_W["q"])
            o.zero_grad(); (loss_scale * loss).backward(); o.step()  # loss_scale: tests step-size vs gradient-scale
        if ep % log_every == 0 or ep == epochs:
            with torch.no_grad():
                tr, va = loss_fn(net, Tr, train_W["q"]).item(), loss_fn(net, Va, val_W["q"]).item()
            hist.append(dict(epoch=ep, train_vol=np.sqrt(tr), val_vol=np.sqrt(va)))
            if not np.isfinite(tr):
                break
    return net, hist


def learned_vol(net, W, dtype=torch.float64):
    with torch.no_grad():
        Wt = to_t(W, dtype)
        r = port_returns(torch.exp(-net(Wt["lam"], W["q"])), Wt["b"], Wt["F"])
    return ann_vol(r.double().numpy())
