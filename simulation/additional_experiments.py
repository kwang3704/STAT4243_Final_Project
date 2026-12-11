"""Mariya-inspired MLP baseline and Rohit-inspired null/effect checks."""
from pathlib import Path
import json,csv
import numpy as np
import torch
from torch import nn
from joint_experiment import *

class MLPVAE(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(320,32),nn.Tanh()); self.mu=nn.Linear(32,4); self.lv=nn.Linear(32,4)
        self.dec=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,160)); self.raw_noise=nn.Parameter(torch.tensor(0.))
    def encode(self,x,m):
        h=self.enc(torch.cat([x*m,m],1)); return self.mu(h),-8+14*torch.sigmoid(self.lv(h))
    def decode(self,z):
        mu=self.dec(z); sd=torch.exp(.5*(-10+15*torch.sigmoid(self.raw_noise))); return mu,torch.ones_like(mu)*sd
    def forward(self,x,m,sample=True):
        mu,lv=self.encode(x,m); z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu; mean,sd=self.decode(z); return mean,sd,mu,lv

def mlp(out):
    out=Path(out); metadata=json.loads((out/'metadata.json').read_text()); seeds=metadata['train_seeds']; reps=metadata['data_seeds']; allrows=[]; gens=[]; details=[]
    torch.set_num_threads(2)
    for rep in reps:
        rd=out/f'replicate_{rep}'; data=np.load(rd/'data.npz'); m=data['mask']; x=(data['x']-data['center'])/data['scale']; observed=np.where(m,x,0); p=data['participant']
        targets=np.zeros_like(m)
        for j,length in enumerate((5,10,20,40)):
            g=make_gaps(m,length,rep+200); select=np.arange(len(x))%4==j; targets[select]=g[select]
        inputmask=m&~targets; tr=data['train_indices']; va=data['validation_indices']
        for seed in seeds:
            model,hist,best=train_neural(observed,m,inputmask,tr,va,seed,metadata['epochs'],model_class=MLPVAE)
            torch.save(model.state_dict(),rd/f'mlp_vae_{seed}.pt'); save_csv(rd/f'mlp_history_{seed}.csv',hist); details.append(dict(replicate=rep,seed=seed,best_epoch=best,epochs_run=len(hist),parameters=sum(z.numel() for z in model.parameters())))
            for split in ['test','story_holdout','double_holdout']:
                ix=data[f'{split}_indices']
                for length in (5,10,20,40):
                    target=make_gaps(m[ix],length,rep+300); im=m[ix]&~target; pred=neural_rec(model,np.where(im,x[ix],0),im)
                    allrows.extend(participant_rows(x[ix],pred,target,p[ix],rep,split,'MLP_VAE',length,seed))
                torch.manual_seed(rep+600+seed)
                with torch.no_grad():
                    mu,sd=model.decode(torch.randn(len(ix),4)); generated=(mu+sd*torch.randn_like(sd)).numpy()
                gens.append(dict(replicate=rep,split=split,model=f'MLP_VAE_seed{seed}',**gen_metrics(x[ix],generated,m[ix])))
            print('MLP',rep,seed,best,flush=True)
    save_csv(out/'mlp_gap_results.csv',allrows); (out/'mlp_generation.json').write_text(json.dumps(gens,indent=2)); (out/'mlp_details.json').write_text(json.dumps(details,indent=2))

def bootstrap(delta,seed=123):
    rng=np.random.default_rng(seed); a=np.asarray(delta); return np.quantile(a[rng.integers(0,len(a),(10000,len(a)))].mean(1),[.025,.975])

def rep_checks(out):
    out=Path(out); rows=[]
    order=np.random.default_rng(2026).permutation(24); train=order[:16]; test=order[20:]
    for effects in [False,True]:
        for seed in [201,202,203,204,205]:
            data=simulate(seed,effects=effects); x=data['x']; m=data['mask']; d=data['design']; p=data['participant']; st=data['story']
            tr=np.flatnonzero(np.isin(p,train)&(st<3)); te=np.flatnonzero(np.isin(p,test)&(st<3))
            scale=x[tr][m[tr]].std(); center=x[tr][m[tr]].mean(); x=np.where(m,(x-center)/scale,0)
            base=SSM().fit_covariance(x[tr],m[tr]); m0=base.with_inputs(x[tr],m[tr],d[tr],[]); m3=base.with_inputs(x[tr],m[tr],d[tr],list(range(8)))
            ll0=m0.forecast(x[te],m[te],d[te])[0]; ll3=m3.forecast(x[te],m[te],d[te])[0]
            delta=[]
            for pid in test:
                sel=p[te]==pid; valid=m[te][sel]; delta.append(float((ll3[sel]-ll0[sel])[valid].mean()*1000))
            ci=bootstrap(delta); rows.append(dict(effects=effects,seed=seed,delta_mnat=float(np.mean(delta)),ci_low=float(ci[0]),ci_high=float(ci[1]),positive_decision=bool(ci[0]>0),optimizer_success=base.optimization['success']))
            print('repcheck',rows[-1],flush=True)
    (out/'null_effect_checks.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',nargs='?',choices=['mlp','null'],default='mlp')
    ap.add_argument('--out',default=str(Path(__file__).parent/'results'))
    args=ap.parse_args()
    if args.mode=='null': rep_checks(args.out)
    else: mlp(args.out)
