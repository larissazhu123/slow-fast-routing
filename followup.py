"""Exploratory checks, chosen after the main results. No new gates are fitted."""
from study import *


def run(cache, out):
    with np.load(cache) as a:
        gate, test = a['gate'], a['test']
    y = (metrics(gate[:, -2])-metrics(gate[:, -3]))[:, 0]
    f, s = metrics(test[:, -3])[:, 0], metrics(test[:, -2])[:, 0]
    d = s-f
    base = strata(test[:, -5], test[:, -4])
    cold = test[:, 2] == 0
    no_score = test[:, 4] == 0
    conf = np.searchsorted(np.quantile(test[:,4], np.arange(1,10)/10),test[:,4],side='right')
    tie = np.random.default_rng(101).random(len(f))
    k = round(.4*len(f))
    seeds, groups = [], []
    for seed in SEEDS:
        pred = train(gate[:,:-5], y, test[:,:-5], seed)
        z = choose(pred,k,tie)
        for key, extra in [('base',np.zeros(len(f))), ('cold',cold), ('empty',no_score),
                           ('confidence',conf), ('empty_and_confidence',2*conf+no_score)]:
            g = np.unique(20*base+extra,return_inverse=True)[1].ravel()
            p = match(z,g)
            seeds.append(dict(seed=seed, control=key, cells=len(np.unique(g)),
                              mixed=np.sum((p>0)&(p<1)), within=np.mean((z-p)*d)))
        for name, mask in [('unseen_last',cold), ('seen_last',~cold), ('no_positive',no_score),
                           ('positive',~no_score), ('long',test[:,-5]>=10), ('short',test[:,-5]<=5)]:
            groups.append(dict(seed=seed,group=name,n=mask.sum(),activation=z[mask].mean(),
                               fast=f[mask].mean(),slow=s[mask].mean(),
                               learned=(f+z*d)[mask].mean(),within=((z-match(z,base))*d)[mask].mean()))
    write(out/'extra_matching.csv',seeds)
    write(out/'extra_groups.csv',groups)
    for rows, key, fields in [(seeds,'control',['cells','mixed','within']),
                              (groups,'group',['n','activation','fast','slow','learned','within'])]:
        for name in sorted(set(r[key] for r in rows)):
            print(name,[(col,round(float(np.mean([r[col] for r in rows if r[key]==name])),8)) for col in fields])


if __name__ == '__main__':
    run(Path('cache/branches.npz'),Path('results'))
