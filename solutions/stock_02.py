"""Stock 2 - 140 rows, 100 features, and a test row from another planet.

What the data is: the 100 features come in 10 blocks of 10 (x1-x10, x11-x20, ...).
Inside a block the features are about 0.6-0.7 correlated, so they all look useful.
Only one feature per block actually drives the price, in six of the blocks:
    x3, x17, x24, x58, x71, x90.

The trap: in the test row every feature is about +-3.3 (outside the training range)
and the signs are scrambled inside each block. A model that spreads weight over
correlated look-alikes (regression on all 100, ridge) multiplies 100 slightly-wrong
weights by 3.3 and lands far away. You need the few true features and nothing else.

Honest error: bigger than a single fit suggests, because a weak feature I missed is
also multiplied by about 3.3. Step 2 below averages over every combination of the
12 most borderline extra features, weighting each combination by how well it fits.
"""
import itertools

import numpy as np
from common import load, ols, predict_with_error, notebook_baseline, report, show

T_ENTER = 3.5      # a feature must beat |t| = 3.5 to enter (strict: we test 100 candidates)
N_EXTRA = 12       # borderline features to average over (2**12 = 4096 combinations)
PRIOR = 0.06       # prior chance that any one leftover feature is real (6 real out of 100)


def t_given(X, y, chosen, j):
    """|t| of feature j when added to the already-chosen features."""
    b, cov, _, _ = ols(np.column_stack([np.ones(len(y)), X[:, chosen + [j]]]), y)
    return abs(b[-1]) / np.sqrt(cov[-1, -1])


def forward_select(X, y):
    """Add the single most helpful feature, one at a time, until none clears T_ENTER."""
    chosen = []
    while True:
        t, j = max((t_given(X, y, chosen, j), j) for j in range(X.shape[1]) if j not in chosen)
        if t < T_ENTER:
            return chosen
        chosen.append(j)


def solve():
    train, test = load(2)
    feats = [c for c in train.columns if c not in ("uid", "price")]
    X, y, x_test = train[feats].values, train["price"].values, test[feats].values[0]
    n = len(y)
    outside = int(((x_test < X.min(0)) | (x_test > X.max(0))).sum())
    print(f"test row: {outside} of {len(feats)} features outside the training range")

    # Step 1: find the sparse model.
    core = forward_select(X, y)
    names = [feats[j] for j in core]
    b, cov, _, sigma = ols(np.column_stack([np.ones(n), X[:, core]]), y)
    pred6, se6, tot6 = predict_with_error(np.r_[1, x_test[core]], b, cov, sigma)
    print("selected:", names)
    print("weights:", show(["intercept"] + names, b))
    print("test values:", show(names, x_test[core]))
    print(f"six-feature fit: prediction {pred6:.2f}, noise sd {sigma:.2f}, weight uncertainty {se6:.2f}, total {tot6:.2f}")

    # Step 2: average over the borderline extras (BIC-weighted model averaging).
    ranked = sorted(((t_given(X, y, core, j), j) for j in range(len(feats)) if j not in core), reverse=True)
    extras = [j for _, j in ranked[:N_EXTRA]]
    print("most borderline leftovers:", [(feats[j], round(float(t), 1)) for t, j in ranked[:6]])
    logw, mus, variances = [], [], []
    for mask in itertools.product([0, 1], repeat=N_EXTRA):
        sel = core + [e for e, m in zip(extras, mask) if m]
        bb, cc, r, s = ols(np.column_stack([np.ones(n), X[:, sel]]), y)
        bic = n * np.log(r @ r / n) + len(sel) * np.log(n)
        logw.append(-bic / 2 + sum(mask) * np.log(PRIOR / (1 - PRIOR)))
        p, _, tot = predict_with_error(np.r_[1, x_test[sel]], bb, cc, s)
        mus.append(p)
        variances.append(tot ** 2)
    w = np.exp(np.array(logw) - max(logw))
    w /= w.sum()
    mus, variances = np.array(mus), np.array(variances)
    pred = float(w @ mus)
    between = float(np.sqrt(w @ (mus - pred) ** 2))
    total = float(np.sqrt(w @ variances + between ** 2))
    print(f"model-averaged: prediction {pred:.2f}, spread between models {between:.2f}, total {total:.2f}")

    base, base_rmse = notebook_baseline(train, test)
    return dict(stock=2, prediction=pred, sigma=total, baseline=base, baseline_rmse=base_rmse,
                note="Six true features out of 100; test row is +-3.3 everywhere. Sparse model only. "
                     "High risk: a looser Bayesian check gave 99.4 +- 8.6.")


if __name__ == "__main__":
    report(solve())
