# Learned Covariance Shrinkage

A small neural network learns how to clean the eigenvalues of a stock covariance matrix, trained end to end on the **realized out-of-sample risk of the minimum-variance portfolio**. On 109 S&P 500 stocks it beats Ledoit–Wolf (2020) nonlinear shrinkage, the standard method, out of sample.

Full write-up: [`report/report.pdf`](report/report.pdf) · slides: [`slides/slides.pdf`](slides/slides.pdf)

**Highlights**
- **2.0% lower out-of-sample portfolio volatility** than Ledoit–Wolf (2020) nonlinear shrinkage on 2020–2026 data, with lower risk in 82% of monthly rebalances.
- **End-to-end training on the decision objective:** the loss is next month's realized portfolio variance, written in closed form in the eigenvalues, so no gradient passes through an eigendecomposition or matrix inverse.
- **Strict walk-forward evaluation:** train 2006–2016, tune 2017–2019, test once on 2020–2026; 95% block-bootstrap interval on the improvement.
- **Optimization study:** loss-scaling and momentum experiments explaining why SGD and Adam need learning rates three orders of magnitude apart.

**Stack:** Python, PyTorch, NumPy, pandas, scikit-learn, matplotlib, LaTeX

## Results

| Estimator | Tune vol (2017–19) | Test vol (2020–26) |
|---|---|---|
| Sample covariance | 10.39% | 16.65% |
| Equal weight (1/N) | 12.74% | 19.80% |
| Ledoit–Wolf linear | 9.90% | 15.95% |
| Ledoit–Wolf nonlinear (2020) | 9.81% | 15.94% |
| **Learned (5 seeds)** | **9.57%** | **15.62%** |

Annualized out-of-sample volatility of the minimum-variance portfolio; lower is better. On the test period the learned estimator is 2.0% less volatile than Ledoit–Wolf nonlinear (95% block-bootstrap interval for the volatility ratio: 0.934 to 0.994), with lower realized risk in 82% of monthly rebalances.

![Validation volatility vs N/T](figures/q_sweep.png)

The sample-covariance portfolio blows up at N = T, the finance version of the double-descent peak; shrinkage removes it.

## What I investigated

1. **Does a learned estimator beat the theory-derived standard?** Yes, by about 2%. Ledoit–Wolf is optimal under its assumptions (stable markets, well-behaved returns, very large N and T); the network learns from what actually happened, and its clearest difference is shrinking the market-factor eigenvalue harder.
2. **Does the optimizer matter?** Tuned, SGD, momentum, RMSprop and Adam reach the same risk. What differs is the learning rate: Adam about 1e-3, SGD about 1. Scaling the loss by c moves SGD's best rate by 1/c and leaves Adam's unchanged, so SGD's large rate is a units effect. Momentum at rate a matches SGD at 10a, the 1/(1−β) effect, until near instability.
3. **Do network size and initialization matter?** No. Nine width × depth settings, five seeds, and zero vs random initialization all land within 0.04 points, and they learn the same eigenvalue map, not just the same score: they differ from each other about half as much as from Ledoit–Wolf.

## How it works

- Every month, draw 50 stocks, estimate the covariance from the past 252 trading days, and hold the minimum-variance portfolio (shorts allowed) for 21 days.
- Keep the sample eigenvectors. A tiny PyTorch MLP (about 1,200 parameters) maps each eigenvalue, with its rank and N/T, to a cleaned eigenvalue.
- The portfolio's out-of-sample returns are a closed-form function of the cleaned eigenvalues, so training never backpropagates through an eigendecomposition or a matrix inverse. Training takes a few seconds on a laptop CPU.
- Walk-forward split: train 2006–2016, tune 2017–2019, test once on 2020–2026.

## Repository

```
get_prices.py     download daily prices (yfinance) -> data/stock_prices.csv
shrinkage.py      data windows, baselines (sample, Ledoit–Wolf linear and nonlinear), the network, training
experiments.py    every experiment -> results/*.csv
figures.py        every figure -> figures/*.png, and prints the numbers quoted in the report
results/          experiment outputs (CSV)
figures/          plots used in the report, slides and this README
report/           LaTeX write-up (report.tex, report.pdf)
slides/           5-minute talk (Beamer slides.tex, slides.pdf, speaker script)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python get_prices.py          # -> data/stock_prices.csv (not tracked)
python experiments.py         # -> results/*.csv, about 15 minutes on one CPU core
python figures.py             # -> figures/*.png
cd report && xelatex report.tex && cd ../slides && pdflatex slides.tex
```

`python experiments.py optim scale` runs only the named experiments. Both LaTeX files also compile on Overleaf: upload the repository as a zip.

## Limitations

The universe is today's surviving large caps (survivorship bias), turnover and transaction costs are ignored, the gain over Ledoit–Wolf is small, and the learned model is worse than Ledoit–Wolf when N > 1.5 T.
