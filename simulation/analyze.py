from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent; OUT=ROOT/'results'
MODELS=['Interpolation','LowRank4','PPCA','MLP_VAE','VAE','SSM0','SSM_ST','Hybrid_unshrunk','Hybrid']
LABELS={'LowRank4':'Masked rank 4','MLP_VAE':'MLP VAE','VAE':'CNN VAE','SSM0':'SSM nuisance','SSM_ST':'SSM + inputs','Hybrid_unshrunk':'Hybrid (lambda=1)','Hybrid':'Hybrid (validated lambda)'}
def read(path):
 with open(path) as f:return list(csv.DictReader(f))
def mean(a):return float(np.mean(a))
def hierarchical_ci(values, seed=123):
 rng=np.random.default_rng(seed); keys=sorted(values); sims=[]
 for _ in range(10000):
  samples=[]
  for k in rng.choice(keys,len(keys),replace=True):
   v=np.array(list(values[k].values())); samples.append(mean(v[rng.integers(0,len(v),len(v))]))
  sims.append(mean(samples))
 return np.quantile(sims,[.025,.975]).tolist()
def main(out=None):
 global OUT
 if out is not None: OUT=Path(out)
 rows=read(OUT/'gap_participant_results.csv')+read(OUT/'mlp_gap_results.csv')
 # Average optimizer seeds first. Each datum below is a participant/gap result, not a window.
 grouped={}
 for r in rows:
  key=(int(r['replicate']),r['split'],r['model'],float(r['gap_seconds']),int(r['participant']))
  grouped.setdefault(key,[]).append(float(r['rmse']))
 scores={k:mean(v) for k,v in grouped.items()}
 summary={}; paired={}
 for split in ['test','story_holdout','double_holdout']:
  summary[split]={}
  for model in MODELS:
   bylength={length:mean([v for k,v in scores.items() if k[1:4]==(split,model,length)]) for length in [.5,1.,2.,4.]}
   summary[split][model]=dict(gap_rmse=bylength,mean_across_lengths=mean(list(bylength.values())))
  for baseline in ['Interpolation','PPCA','SSM_ST','VAE','MLP_VAE']:
   vals={}
   for k,v in scores.items():
    rep,sp,model,length,pid=k
    if sp==split and model=='Hybrid':
     other=scores[(rep,sp,baseline,length,pid)]
     vals.setdefault(rep,{}).setdefault(pid,[]).append(other-v)
   vals={rep:{pid:mean(a) for pid,a in people.items()} for rep,people in vals.items()}
   paired[(split,baseline)]=dict(improvement=mean([mean(list(v.values())) for v in vals.values()]),ci=hierarchical_ci(vals),per_replicate=[mean(list(v.values())) for v in vals.values()])
 forecasts=read(OUT/'forecast_participant_results.csv'); fs={}
 for split in ['test','story_holdout','double_holdout']:
  fs[split]={}
  for model in ['SSM0','SSM_S','SSM_T','SSM_ST']:
   sr=[r for r in forecasts if r['split']==split and r['model']==model]
   fs[split][model]={k:mean([float(r[k]) for r in sr]) for k in ['log_density','coverage90','innovation_acf1']}
  gain={}
  for r in forecasts:
   if r['split']==split and r['model']=='SSM_ST':
    match=next(v for v in forecasts if v['split']==split and v['model']=='SSM0' and v['replicate']==r['replicate'] and v['participant']==r['participant'])
    gain.setdefault(int(r['replicate']),{})[int(r['participant'])]=1000*(float(r['log_density'])-float(match['log_density']))
  fs[split]['gain_mnat_ci']=hierarchical_ci(gain)
  fs[split]['gain_mnat']=mean([mean(list(v.values())) for v in gain.values()])
 gens=json.loads((OUT/'generation_results.json').read_text())+json.loads((OUT/'mlp_generation.json').read_text()); gs={}
 for split in ['test','story_holdout','double_holdout']:
  gs[split]={}
  for name,prefix in [('PPCA','PPCA'),('SSM_ST','SSM_ST'),('VAE','VAE_seed'),('MLP_VAE','MLP_VAE_seed')]:
   sr=[r for r in gens if r['split']==split and r['model'].startswith(prefix)]
   gs[split][name]={k:mean([r[k] for r in sr]) for k in ['amplitude_w1','slope_w1','acf_mae']}
   gs[split][name]['acf_generated']=np.mean([r['acf_generated'] for r in sr],axis=0).tolist()
   gs[split][name]['acf_observed']=np.mean([r['acf_observed'] for r in sr],axis=0).tolist()
 # Accounting uses one baseline row per participant and gap length (no duplicated seeds).
 counts={}
 for split in ['test','story_holdout','double_holdout']:
  rr=[r for r in rows if r['split']==split and r['model']=='PPCA' and float(r['gap_seconds'])==4]
  counts[split]=dict(gaps=sum(int(r['n_targets'])//40 for r in rr),participant_dataset_pairs=len(rr))
 result=dict(gap_results=summary,paired_hybrid={f'{s}:{b}':v for (s,b),v in paired.items()},forecast=fs,generation=gs,target_counts=counts)
 (OUT/'analysis_summary.json').write_text(json.dumps(result,indent=2))
 # Compact publication figures, no chart title duplication in report captions.
 plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,2,figsize=(10.2,3.6),layout='constrained')
 colors={'Interpolation':'#737373','PPCA':'#9467bd','VAE':'#e58b28','MLP_VAE':'#b34d45','SSM_ST':'#207f91','Hybrid':'#17395c'}
 for model in colors:
  axes[0].plot([.5,1,2,4],list(summary['test'][model]['gap_rmse'].values()),'o-',lw=1.5,label=LABELS.get(model,model),color=colors[model])
 axes[0].set(xlabel='Artificial gap length (seconds)',ylabel='Participant-macro gap RMSE',xticks=[.5,1,2,4]); axes[0].legend(fontsize=7,frameon=False)
 for model in ['PPCA','VAE','MLP_VAE','SSM_ST']:
  axes[1].plot([.1,1,3],gs['test'][model]['acf_generated'],'o-',label=LABELS.get(model,model),color=colors.get(model))
 axes[1].plot([.1,1,3],gs['test']['PPCA']['acf_observed'],'o--',color='black',label='Observed')
 axes[1].set(xlabel='Lag (seconds)',ylabel='Mean within-window correlation'); axes[1].legend(fontsize=7,frameon=False)
 fig.savefig(OUT/'comparison.pdf'); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
 example=json.loads((OUT/'example.json').read_text()); t=np.arange(160)/10; visible=np.array(example['visible']); target=np.array(example['target'])
 fig,ax=plt.subplots(figsize=(10.2,2.6),layout='constrained')
 ax.plot(t,np.where(visible,example['x'],np.nan),color='black',lw=1,label='Available input')
 ax.plot(t[target],np.array(example['x'])[target],':',color='black',label='Withheld target')
 for model in ['PPCA','VAE','SSM_ST','Hybrid']:ax.plot(t,example[model],lw=1.2,label=LABELS.get(model,model),color=colors.get(model))
 ax.axvspan(t[target][0],t[target][-1],alpha=.08,color='gray'); ax.set(xlabel='Time within window (seconds)',ylabel='Standardized pupil'); ax.legend(fontsize=7,ncol=3,frameon=False)
 fig.savefig(OUT/'gap_example.pdf');fig.savefig(OUT/'gap_example.png',dpi=180); plt.close(fig)
 print(json.dumps(result,indent=2))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(OUT)); args=ap.parse_args(); main(args.out)
