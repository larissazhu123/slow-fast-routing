"""Build one frozen pair of rankings per example from the public Beauty file."""
from pathlib import Path
import argparse
import hashlib
import urllib.request
import numpy as np
from scipy import sparse

URL = 'https://raw.githubusercontent.com/kang205/SASRec/master/data/Beauty.txt'
SHA = '3cd3d56cee682f5118f22d0443d5d27116075c719ec83bfdfa3e45df33a95e12'


def histories(path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the SASRec release of Beauty.txt. See README.md.')
    u, item = np.loadtxt(path, dtype=np.int64).T
    assert np.all(np.diff(u) >= 0)
    assert np.unique(u * (item.max() + 1) + item).size == u.size
    seq = np.split(item, np.flatnonzero(np.diff(u)) + 1)
    return [h for h in seq if len(h) >= 5], int(item.max()) + 1


def fit(seq, n):
    # Columns are item incidence vectors. No penultimate or final event enters.
    rows = np.repeat(np.arange(len(seq)), [len(h)-2 for h in seq])
    cols = np.concatenate([h[:-2] for h in seq])
    x = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(seq), n))
    pop = np.asarray(x.sum(axis=0)).ravel()
    x = x.multiply(1 / np.sqrt(np.maximum(1, pop))).tocsr()
    sim = (x.T @ x).tocsr()
    sim.setdiag(0)
    sim.eliminate_zeros()
    sim.sort_indices()
    fallback = np.lexsort((np.arange(1, n), -pop[1:])) + 1
    return pop, sim, fallback


def top(scores, seen, fallback):
    # Exact top ten for nonnegative scores. All omitted items have score 0.
    scores[seen] = -1
    pos = np.flatnonzero(scores > 0)
    if len(pos) > 10:
        cut = np.partition(scores[pos], -10)[-10]
        pos = pos[scores[pos] >= cut]
    ids = pos[np.lexsort((pos, -fallback[0][pos], -scores[pos]))][:10].tolist()
    if len(ids) < 10:
        for i in fallback[1]:
            if scores[i] == 0:
                ids.append(i)
                if len(ids) == 10:
                    break
    return np.array(ids)


def score(h, pop, sim, order):
    # One lookup for Fast. The selector only sees these quantities and prefix counts.
    last = h[-1]
    fast = sim.getrow(last).toarray().ravel()
    related = fast[h[:-1]]
    f = top(fast, h, (pop, order))
    p = pop[h]
    feat = [np.log(len(h)), np.log1p(p.mean()), np.log1p(p[-1]),
            np.log1p(p.std()), fast[f[0]], fast[f[0]]-fast[f[1]],
            fast[f].mean(), related.max(), related.mean(), (related > 0).mean()]
    # Iterate attention on the observed items. Start from the most recent item.
    hist = sim[h]
    kernel = hist[:, h].toarray()
    weights = np.zeros(len(h))
    weights[-1] = 1
    prior = -.5 * np.log(np.arange(len(h), 0, -1))
    for _ in range(2):
        logits = prior + 4 * (kernel @ weights)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
    slow = np.asarray(hist.T @ weights).ravel()
    s = top(slow, h, (pop, order))
    return feat, f, s, p.mean()


def rank(ids, y):
    ix = np.flatnonzero(ids == y)
    return 1 + int(ix[0]) if ix.size else 0


def build(path, out):
    seq, n = histories(path)
    print(len(seq), 'users,', sum(len(h)-2 for h in seq), 'prefix events,', n-1, 'catalog items', flush=True)
    data = {name: np.empty((len(seq), 15)) for name in ('gate','test')}
    folds = np.random.default_rng(567).permutation(len(seq)) % 2
    for fold in range(2):
        # Exclude the focal user from the incidence matrix even for gate examples.
        reference = [h for i, h in enumerate(seq) if folds[i] != fold]
        pop, sim, order = fit(reference, n)
        print('fold', fold, 'reference events', int(pop.sum()), flush=True)
        for name, k in [('gate', 2), ('test', 1)]:
            for i in np.flatnonzero(folds == fold):
                row = seq[i]
                h = row[:-k]
                features, f, s, popularity = score(h, pop, sim, order)
                y = row[-k]
                data[name][i] = features + [len(h), popularity, rank(f, y), rank(s, y), pop[y]]
            print('scored', fold, name, flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/Beauty.txt'))
    parser.add_argument('--out', type=Path, default=Path('cache/branches.npz'))
    args = parser.parse_args()
    build(args.data, args.out)
