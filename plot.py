"""Draw the budget sweep and the per-seed paired differences."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


def plot(source=Path('results/runs.csv'), target=Path('report/budgets.pdf')):
    with source.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r['metric']=='ndcg']
    def get(key):
        return np.array([[float(r[key]) for r in rows if float(r['budget'])==b] for b in (.2,.4,.6)])
    plt.rcParams.update({'font.size':8.3, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#94a3ad', 'axes.labelcolor':'#243543',
                         'xtick.color':'#334956','ytick.color':'#334956','pdf.fonttype':42})
    fig,(a,b) = plt.subplots(1,2,figsize=(6.5,2.44),gridspec_kw={'width_ratios':[1.2,1]})
    fig.subplots_adjust(left=.118,right=.986,bottom=.205,top=.77,wspace=.46)
    x = np.array([20,40,60])
    for ax in (a,b):
        ax.set_xlabel('Users routed to Slow (%)',labelpad=3)
        ax.set_xticks(x)
        ax.set_xlim(14,66)
        ax.grid(axis='y',color='#e1e6e8',linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5,pad=3)
    for key,label,c,marker,ls in [('learned','Learned','#006d6a','o','-'),('matched','Matched','#b64a23','s','-'),
                                  ('uniform','Uniform','#455c79','^','--'),('fast','Fast only','#5c6064','',':')]:
        m = get(key).mean(1)
        a.plot(x,m,color=c,marker=marker,ms=4,label=label,ls=ls,lw=1.45)
    a.set_ylabel('NDCG@10')
    a.set_ylim(.0133,.01545)
    a.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=7.8,
             borderaxespad=.08,columnspacing=.9,handlelength=1.6,handletextpad=.45)
    v = get('within')*1000
    for j in range(5):
        b.scatter(x+(j-2)*1.55,v[:,j],marker='o',s=16,facecolor='white',edgecolor='#006d6a',
                  linewidths=.9,label='One seed' if j==0 else None)
    b.scatter(x,v.mean(1),marker='D',s=18,c='#172f42',label='Mean',zorder=4)
    b.set_ylim(0,1.6)
    b.set_yticks([0,.4,.8,1.2,1.6])
    b.set_ylabel('Learned minus matched\n(NDCG@10 × 1,000)')
    b.legend(loc='lower center',bbox_to_anchor=(.5,1.05),ncol=2,frameon=False,fontsize=7.8,
             columnspacing=.7,handlelength=1.4,handletextpad=.25)
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target)
    plt.close(fig)


if __name__ == '__main__':
    plot()
