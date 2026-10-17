"""Fit a small MLP gate and test conditional reassignment of a fixed Slow budget."""
import argparse
import csv
from pathlib import Path
import numpy as np

SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (.2, .4, .6)


def metrics(r):
    return np.column_stack((np.where(r > 0, 1 / np.log2(1 + np.maximum(r, 1)), 0), r > 0))


def train(x, y, test, seed):
    # A signed regression target distinguishes damage from a tie.
    rng = np.random.default_rng(seed)
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-8)
    x, test = (x-mu)/sd, (test-mu)/sd
    params = [rng.normal(0, .25, (x.shape[1], 16)), np.zeros(16),
              rng.normal(0, .05, 16), np.zeros(1)]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    w, b, a, c = params
    step = 0
    for _ in range(12):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 512):
            idx = order[start:start+512]
            h = np.tanh(x[idx] @ w + b)
            err = (h @ a + c - 10*y[idx]) / len(idx)
            dh = (err[:, None] * a) * (1-h*h)
            grads = [x[idx].T @ dh, dh.sum(0), h.T @ err, np.array([err.sum()])]
            step += 1
            for p, g, ma, va in zip(params, grads, m, v):
                ma[:] = .9*ma + .1*g
                va[:] = .999*va + .001*g*g
                p -= .003 * (ma/(1-.9**step)) / (np.sqrt(va/(1-.999**step)) + 1e-8)
    return (np.tanh(test @ w + b) @ a + c) / 10


def choose(score, k, tie):
    mask = np.zeros(len(score))
    mask[np.lexsort((tie, -score))[:k]] = 1
    return mask


def strata(length, pop, bins=5):
    edges = np.quantile(pop, np.arange(1, bins) / bins)
    raw = length.astype(int)*bins + np.searchsorted(edges, pop, side='right')
    return np.unique(raw, return_inverse=True)[1].ravel()


def match(z, group):
    # Exact mean of all within-cell permutations, with no Monte Carlo noise.
    return (np.bincount(group, weights=z) / np.bincount(group))[group]


def compare(f, s, z, group):
    pool, local = np.full(len(z), z.mean()), match(z, group)
    assert np.allclose(np.bincount(group, weights=local), np.bincount(group, weights=z))
    d = s-f
    def value(mask):
        return (f + mask[:, None]*d).mean(0)
    return dict(fast=f.mean(0), slow=s.mean(0), uniform=value(pool),
                matched=value(local), learned=value(z),
                total=value(z)-value(pool), between=value(local)-value(pool),
                within=value(z)-value(local), vs_fast=value(z)-f.mean(0))


def boot(d, z, group, draws=2000):
    # Sample users in pairs of potential outcomes. Recompute cell means per draw.
    # Average assignments across seeds first, since contrasts are linear in z.
    rng = np.random.default_rng(567)
    out = []
    for _ in range(draws):
        j = rng.integers(len(z), size=len(z))
        r, a, g = z[j], d[j], group[j]
        den = np.bincount(g)
        p = np.bincount(g, weights=r) / np.maximum(1, den)
        out.append([np.mean((r-r.mean())*a), np.mean((p[g]-r.mean())*a),
                    np.mean((r-p[g])*a), np.mean(r*a)])
    return np.percentile(out, [2.5, 97.5], axis=0).T


def write(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(data, out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(data) as a:
        gate, test = a['gate'], a['test']
    assert np.all(gate[:, :-5].std(0) > 1e-6), "Constant gate input. Check prefix exclusion."
    y = (metrics(gate[:, -2])-metrics(gate[:, -3]))[:, 0]
    length, popularity = test[:, -5], test[:, -4]
    group = strata(length, popularity)
    f, s = metrics(test[:, -3]), metrics(test[:, -2])
    d = s[:, 0]-f[:, 0]
    n = len(d)
    tie = np.random.default_rng(101).random(n)
    records, sensitivity, masks = [], [], []
    for seed in SEEDS:
        pred = train(gate[:, :-5], y, test[:, :-5], seed)
        print(seed, 'unique scores', len(np.unique(pred)), flush=True)
        assert np.isfinite(pred).all() and len(np.unique(pred)) > n/2
        for budget in BUDGETS:
            k = round(budget*n)
            z = choose(pred, k, tie)
            stats = compare(f, s, z, group)
            assert np.isclose(stats['within'][0]+stats['between'][0], stats['total'][0])
            for j, name in enumerate(('ndcg', 'hr')):
                records.append(dict(seed=seed, budget=budget, metric=name, calls=k,
                                    **{key: val[j] for key, val in stats.items()}))
            if budget == .4:
                masks.append(z)
                for bins in (1, 5, 10):
                    g = strata(length, popularity, bins)
                    sensitivity.append(dict(seed=seed, bins=bins, cells=len(np.unique(g)),
                                            within=np.mean((z-match(z, g))*d)))
    write(out/'runs.csv', records)
    write(out/'sensitivity.csv', sensitivity)
    summary = []
    for name in ('ndcg', 'hr'):
        for b in BUDGETS:
            rows = [r for r in records if r['metric']==name and r['budget']==b]
            for policy in stats:
                scores = np.array([r[policy] for r in rows])
                summary.append(dict(metric=name, budget=b, policy=policy,
                                    mean=scores.mean(), sd=scores.std(ddof=1)))
    write(out/'summary.csv', summary)
    z = np.mean(masks, axis=0)
    ci = boot(d, z, group)
    write(out/'intervals.csv', [dict(contrast=key, low=low, high=high)
                                for key, (low, high) in zip(('total','between','within','vs_fast'),ci)])
    # A falsification check. A policy whose probabilities depend only on the cell
    # has zero within-cell gain, even if its allocation across cells is excellent.
    placebo = match(z, group)
    assert np.allclose(match(placebo, group), placebo)
    groups = []
    for name, ix in [('all', length>0), ('4-5', length<=5), ('6-9', (length>=6)&(length<=9)),
                     ('10+', length>=10), ('bottom pop',popularity<np.quantile(popularity,.2)),
                     ('top pop',popularity>=np.quantile(popularity,.8))]:
        groups.append(dict(group=name, n=ix.sum(), fast=f[ix,0].mean(), slow=s[ix,0].mean(),
                           advantage=d[ix].mean(), activation=z[ix].mean()))
    write(out/'groups.csv',groups)
    info = dict(n=n, cells=len(np.unique(group)), singleton_users=np.sum(np.bincount(group)==1),
                cold_targets=np.sum(test[:,-1]==0), helped=np.sum(d>0), hurt=np.sum(d<0),
                ties=np.sum(d==0), placebo=np.mean((placebo-match(placebo,group))*d),
                selected_helped=np.sum(z[d>0]), selected_hurt=np.sum(z[d<0]),
                matched_helped=np.sum(placebo[d>0]), matched_hurt=np.sum(placebo[d<0]),
                mixed_users_mean=np.mean([np.sum((match(a,group)>0)&(match(a,group)<1)) for a in masks]))
    write(out/'diagnostics.csv',[info])
    print(info)
    print('Paper Table 5 random mixture under frozen branches:', .6*.0418+.4*.0431)
    print('Paper Table 8 learned cost:', 1+2*.402)
    for row in summary:
        if row['metric']=='ndcg' and row['budget']==.4:
            print(row)
    print(ci)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('cache/branches.npz'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    analyze(args.data, args.out)
