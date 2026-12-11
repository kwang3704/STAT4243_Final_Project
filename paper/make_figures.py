"""Redraw report figures from saved empirical summaries and verified simulation tables.

This script does not train models or regenerate simulations.
Run from any directory: python make_figures.py
Requires numpy and matplotlib.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.labelsize': 9,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
blue, teal, orange, gray = '#27658A', '#26786C', '#C77B25', '#68717A'

prior = json.loads((ROOT/'data/prior_predictive_summary_checks.json').read_text())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.55), constrained_layout=True)
scores = {r['model']: float(r['test_rmse']) for r in csv.DictReader((ROOT/'data/empirical_results.csv').open())}
vae_errors = np.array([scores[f'vae_mlp_seed{seed}'] for seed in [17,29,43]])
errors = [scores['masked_rank4'], scores['ppca'], vae_errors.mean()]
ax[0].bar([0,1,2], errors, width=.62, color=[gray,blue,orange], alpha=.9)
ax[0].scatter(np.array([1.88,2,2.12]),vae_errors, s=18, facecolors='white',edgecolors='black',zorder=3)
ax[0].set_xticks([0,1,2],['Masked\nrank four','PPCA','MLP VAE\n(3 seeds)'])
ax[0].set_ylabel('Reconstruction RMSE (recorded units)')
ax[0].set_ylim(0,170);ax[0].set_title('(a) Held-out empirical windows',loc='left',fontsize=9.5)
for i,v in enumerate(errors): ax[0].text(i,v+4,f'{v:.1f}',ha='center',fontsize=8)
keys=['ppca','vae_mlp_seed17','vae_mlp_seed29','vae_mlp_seed43']
def corr(k,part): return prior[k][part]['lag1_correlation']['mean']
means=[corr('ppca','prior_mean_function'),np.mean([corr(k,'prior_mean_function') for k in keys[1:]])]
noisy=[corr('ppca','prior_noisy_observations'),np.mean([corr(k,'prior_noisy_observations') for k in keys[1:]])]
xs=np.arange(2)
ax[1].bar(xs-.17,means,.32,label='Decoder means',color=blue)
ax[1].bar(xs+.17,noisy,.32,label='Full noisy samples',color=orange)
obs=prior['observed_test_summary_distribution']['lag1_correlation']['mean']
ax[1].axhline(obs,color=teal,lw=1.3,ls='--',label='Observed windows')
ax[1].set_xticks(xs,['PPCA','MLP VAE'])
ax[1].set_ylabel('Mean adjacent-bin correlation')
ax[1].set_ylim(0,1.08)
ax[1].set_title('(b) Prior generation at 0.1 s lag',loc='left',fontsize=9.5)
ax[1].legend(loc='center right',frameon=False,fontsize=7.5)
for a in ax:a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
fig.savefig(OUT/'empirical_diagnostics.pdf');plt.close(fig)

rows={r['method']:[float(r[k]) for k in ['0.5s','1s','2s','4s']] for r in csv.DictReader((ROOT/'data/simulation_gap_results.csv').open())}
fig, ax = plt.subplots(figsize=(6.9,2.6),constrained_layout=True)
x=np.array([.5,1,2,4])
styles=[('Interpolation',gray,'o','-'),('PPCA',blue,'s','-'),
        ('MLP VAE',orange,'^','-'),('SSM0','#8D608D','d','-'),
        ('SSM-ST',teal,'o','-'),('Hybrid (validated lambda)','#17232E','x','--')]
for name,c,m,ls in styles:
 ax.plot(x,rows[name],color=c,marker=m,ls=ls,lw=1.4,ms=4,label=name)
ax.set_xscale('log',base=2);ax.set_xticks(x,['0.5','1','2','4'])
ax.set_xlabel('Artificial gap length (seconds)')
ax.set_ylabel('Participant-macro RMSE\n(standardized simulation units)')
ax.set_ylim(.13,.315);ax.grid(alpha=.18)
ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=8)
fig.savefig(OUT/'gap_recovery.pdf');plt.close(fig)
print('Created empirical_diagnostics.pdf and gap_recovery.pdf')
