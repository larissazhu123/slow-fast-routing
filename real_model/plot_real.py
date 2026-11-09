"""Figure 1 for the updated report: the authors' Transformer (left) and the
learned-minus-matched gap per seed for both experiments (right)."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

TEAL, ORANGE, NAVY, GRAY, CONTEXT = '#00897b', '#c2502a', '#455c79', '#5c6064', '#7d8891'


def load(path):
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh) if r['metric'] == 'ndcg']
    return lambda key: np.array([[float(r[key]) for r in rows if float(r['budget']) == b]
                                 for b in (.2, .4, .6)])


def plot(real, small, target):
    R, S = load(real), load(small)
    plt.rcParams.update({'font.size': 8.3, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#94a3ad', 'axes.labelcolor': '#243543',
                         'xtick.color': '#334956', 'ytick.color': '#334956', 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.44), gridspec_kw={'width_ratios': [1.2, 1]})
    fig.subplots_adjust(left=.118, right=.986, bottom=.205, top=.77, wspace=.46)
    x = np.array([20, 40, 60])
    for ax in (a, b):
        ax.set_xlabel('Users routed to Slow (%)', labelpad=3)
        ax.set_xticks(x)
        ax.set_xlim(14, 66)
        ax.grid(axis='y', color='#e1e6e8', linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, pad=3)
    for key, label, c, marker, ls in [('learned', 'Learned', TEAL, 'o', '-'),
                                      ('matched', 'Matched', ORANGE, 's', '-'),
                                      ('uniform', 'Uniform', NAVY, '^', '--'),
                                      ('fast', 'Fast only', GRAY, '', ':')]:
        a.plot(x, R(key).mean(1), color=c, marker=marker, ms=4, label=label, ls=ls, lw=1.45)
    a.set_ylabel('NDCG@10 (Transformer)')
    a.set_ylim(.0190, .0214)
    a.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    a.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=7.8,
             borderaxespad=.08, columnspacing=.9, handlelength=1.6, handletextpad=.45)
    for get, label, c, marker, off, fill in [(R, 'Transformer', TEAL, 'o', -2.6, TEAL),
                                             (S, 'Item-based', CONTEXT, 's', 2.6, 'white')]:
        v = get('within') * 1000
        for j in range(v.shape[1]):
            b.scatter(x + off + (j - 2) * .75, v[:, j], marker=marker, s=13, facecolor=fill,
                      edgecolor=c, linewidths=.8, alpha=.85, label=label if j == 0 else None)
        b.scatter(x + off, v.mean(1), marker='_', s=90, c='#172f42', linewidths=1.6, zorder=4,
                  label='Mean' if get is R else None)
    b.set_ylim(0, 1.6)
    b.set_yticks([0, .4, .8, 1.2, 1.6])
    b.set_ylabel('Learned minus matched\n(NDCG@10 × 1,000)')
    b.legend(loc='lower center', bbox_to_anchor=(.5, 1.05), ncol=3, frameon=False, fontsize=7.8,
             columnspacing=.6, handlelength=1.2, handletextpad=.2)
    fig.savefig(target)
    plt.close(fig)


if __name__ == '__main__':
    plot(*sys.argv[1:4])
