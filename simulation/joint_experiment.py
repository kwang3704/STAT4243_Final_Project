"""Milestone 3: simulation comparison combining the team's three proposals.
Common implementations adapted from the proposals, not their separate experiments.
"""
from pathlib import Path
import argparse, copy, csv, json, time, platform
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, wasserstein_distance
from numba import njit
import torch
from torch import nn
from window_models import PPCA, VAE

D=160; FS=10; K=4

def simulate(seed, effects=True):
    rng=np.random.default_rng(seed); T=1920; t=np.arange(T)/FS
    xs=[]; masks=[]; designs=[]; people=[]; stories=[]; clean=[]
    beta=np.array([0,.35,-.25,.15]) if effects else np.zeros(4)
    for pid in range(24):
        offset=rng.normal(0,.6); bperson=beta+rng.normal(0,.07,4)*(1 if effects else 0)
        gain=rng.normal(.6,.12) if effects else 0
        for story in range(4):
            order=rng.permutation(4); ctx=order[np.minimum((t//48).astype(int),3)]
            events=np.zeros(T); events[np.array([480,960,1440])]=1
            u=80
            while u<T:
                events[u]=1; u+=int(FS*(6+rng.exponential(14)))
            sust=lfilter([1-np.exp(-.1/4)],[1,-np.exp(-.1/4)],bperson[ctx])
            tt=np.arange(60)/FS
            kernel=(tt/.93)**10.1*np.exp(10.1*(1-tt/.93)); kernel[0]=0
            transient=np.convolve(events,kernel)[:T]*gain
            slow=lfilter([1],[1,-np.exp(-.1/100)],rng.normal(0,.014,T))
            fast=lfilter([1],[1,-1.3,.42],rng.normal(0,.025,T))
            # Different kernel, AR order and noise law from the fitted SSM.
            signal=offset+slow+fast+sust+transient
            noise=rng.standard_t(4,T)*rng.uniform(.035,.065)
            outlier=rng.random(T)<.002; noise[outlier]+=rng.choice([-1.5,1.5],outlier.sum())
            y=signal+noise
            mask=np.ones(T,bool)
            for _ in range(30):
                start=rng.integers(0,T-12); mask[start:start+rng.integers(3,12)]=False
            for _ in range(3):
                start=rng.integers(0,T-30); mask[start:start+rng.integers(10,31)]=False
            # Known stimulus inputs, never estimated from the pupil outcome.
            design=np.zeros((T,8))
            for c in range(1,4): design[:,c-1]=lfilter([1-np.exp(-.1/2)],[1,-np.exp(-.1/2)],(ctx==c).astype(float))
            prev=events.astype(float); rho=np.exp(-.1/.3)
            for j in range(5):
                inp=prev if j==0 else np.r_[0,prev[:-1]]
                prev=lfilter([1-rho],[1,-rho],inp)
                design[:,j+3]=prev
            for start in range(0,T,D):
                m=mask[start:start+D]
                if m.mean()<.8: continue
                xs.append(y[start:start+D]); masks.append(m); designs.append(design[start:start+D]); clean.append(signal[start:start+D]); people.append(pid); stories.append(story)
    return dict(x=np.array(xs),mask=np.array(masks),design=np.array(designs),clean=np.array(clean),participant=np.array(people),story=np.array(stories))

@njit(cache=True)
def whiten(y,mask,design,f,q,r):
    n,T=y.shape; nf=design.shape[2]; z=np.empty((n,T,nf+1)); vari=np.empty((n,T));
    for i in range(n):
        state=np.zeros((3,nf+1)); P=np.diag(np.array([1.,q[1]/(1-f[1]**2),q[2]/(1-f[2]**2)]))
        for t in range(T):
            for a in range(3):
                state[a]*=f[a]
                for b in range(3): P[a,b]*=f[a]*f[b]
                P[a,a]+=q[a]
            S=P.sum()+r; vari[i,t]=S
            v=np.empty(nf+1); v[0]=y[i,t]-state[:,0].sum()
            for j in range(nf): v[j+1]=design[i,t,j]-state[:,j+1].sum()
            z[i,t]=v/np.sqrt(S)
            if mask[i,t]:
                gain=P.sum(axis=1)/S
                for a in range(3):
                    for j in range(nf+1): state[a,j]+=gain[a]*v[j]
                P-=np.outer(gain,gain)*S
    return z,vari

@njit(cache=True)
def smooth_residual(y,mask,f,q,r):
    n,T=y.shape; means=np.empty((n,T)); observation_var=np.empty((n,T))
    for i in range(n):
        filt=np.zeros((T,3)); cov=np.zeros((T,3,3)); pred=np.zeros((T,3)); pcov=np.zeros((T,3,3))
        a=np.zeros(3); P=np.diag(np.array([1.,q[1]/(1-f[1]**2),q[2]/(1-f[2]**2)]))
        for t in range(T):
            a=f*a; P=(f[:,None]*P)*f[None,:]+np.diag(q); pred[t]=a; pcov[t]=P
            if mask[i,t]:
                S=P.sum()+r; gain=P.sum(axis=1)/S; a=a+gain*(y[i,t]-a.sum()); P=P-np.outer(gain,gain)*S
            filt[t]=a; cov[t]=P
        a=filt[-1].copy(); P=cov[-1].copy(); means[i,-1]=a.sum(); observation_var[i,-1]=P.sum()+r
        for t in range(T-2,-1,-1):
            C=(cov[t]*f[None,:])@np.linalg.inv(pcov[t+1])
            a=filt[t]+C@(a-pred[t+1]); P=cov[t]+C@(P-pcov[t+1])@C.T
            means[i,t]=a.sum(); observation_var[i,t]=max(P.sum()+r,1e-8)
    return means,observation_var

class SSM:
    """Reduced Rohit-inspired model: offset + slow AR + fast AR, known input means.
    Covariance fitted once on M0; M1/M2/M3 coefficients use GLS with that covariance.
    All imputation models see the same 16 s context, unlike Rohit's whole-story fit.
    """
    def fit_covariance(self,x,m):
        empty=np.zeros((*x.shape,0))
        def decode(v):
            return np.array([1.,np.exp(-.1/60),expit(v[0])*.99]),np.array([0.,np.exp(v[1]),np.exp(v[2])]),float(np.exp(v[3]))
        def loss(v):
            f,q,r=decode(v); z,S=whiten(x,m,empty,f,q,r)
            return float((.5*(z[:,:,0]**2+np.log(S)+np.log(2*np.pi)))[m].mean())
        opt=minimize(loss,np.array([2.,-8.,-6.,-5.]),method='L-BFGS-B',bounds=[(-4,5),(-14,-1),(-14,-1),(-14,-1)],options=dict(maxiter=65,ftol=1e-8))
        self.f,self.q,self.r=decode(opt.x); self.optimization=dict(success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),objective=float(opt.fun))
        return self
    def with_inputs(self,x,m,design,columns):
        model=copy.deepcopy(self); model.columns=list(columns)
        z,_=whiten(x,m,design[:,:,columns],self.f,self.q,self.r)
        if len(columns):
            X=z[:,:,1:][m]; y=z[:,:,0][m]; model.coef=np.linalg.solve(X.T@X+1e-6*np.eye(len(columns)),X.T@y)
        else: model.coef=np.zeros(0)
        return model
    def mean(self,design):
        return design[:,:,self.columns]@self.coef if self.columns else np.zeros(design.shape[:2])
    def predict(self,x,m,design):
        mean=self.mean(design); smooth,var=smooth_residual(np.where(m,x-mean,0),m,self.f,self.q,self.r)
        return mean+smooth,var
    def forecast(self,x,m,design):
        y=x-self.mean(design); z,var=whiten(np.where(m,y,0),m,np.zeros((*x.shape,0)),self.f,self.q,self.r)
        standardized=z[:,:,0]; ll=-.5*(standardized**2+np.log(var)+np.log(2*np.pi))
        return ll,standardized,var
    def generate(self,design,rng):
        n,T=design.shape[:2]; state=rng.normal(size=(n,3))*np.sqrt([1,self.q[1]/(1-self.f[1]**2),self.q[2]/(1-self.f[2]**2)])
        y=self.mean(design).copy()
        for t in range(T):
            state=state*self.f+rng.normal(size=(n,3))*np.sqrt(self.q)
            y[:,t]+=state.sum(1)+rng.normal(size=n)*np.sqrt(self.r)
        return y

class LowRank:
    def fit(self,x,m,iterations=80):
        self.mean=(x*m).sum(0)/m.sum(0); filled=np.where(m,x,self.mean)
        _,_,vt=np.linalg.svd(filled-self.mean,full_matrices=False); self.w=vt[:4].T
        for _ in range(iterations):
            z=self.encode(x,m)
            lhs=np.einsum('nd,ni,nj->dij',m,z,z); rhs=np.einsum('nd,ni->di',m*(x-self.mean),z)
            self.w=np.linalg.solve(lhs+1e-6*np.eye(4),rhs[...,None])[...,0]
        return self
    def encode(self,x,m):
        lhs=np.einsum('nd,di,dj->nij',m,self.w,self.w); rhs=((x-self.mean)*m)@self.w
        return np.linalg.solve(lhs+1e-6*np.eye(4),rhs[...,None])[...,0]
    def reconstruct(self,x,m): return self.mean+self.encode(x,m)@self.w.T

def make_gaps(mask,length,seed):
    """A shared center lies in an observed 44-sample stretch for every gap length."""
    rng=np.random.default_rng(seed); targets=np.zeros_like(mask)
    for i,m in enumerate(mask):
        starts=[a for a in range(8,D-52) if m[a:a+44].all()]
        if starts:
            a=starts[rng.integers(len(starts))]; center=a+22; start=center-length//2
            targets[i,start:start+length]=True
    return targets

def train_neural(target,original_mask,input_mask,train,val,seed,epochs=160,model_class=VAE):
    torch.manual_seed(seed); model=model_class(); opt=torch.optim.Adam(model.parameters(),lr=.001)
    x=torch.tensor(target,dtype=torch.float32); inp=torch.tensor(input_mask,dtype=torch.float32); valid=torch.tensor(original_mask,dtype=torch.float32)
    best=float('inf'); best_epoch=0; stale=0; history=[]
    vt=torch.tensor(val); missing=(valid-inp)[vt]; assert missing.sum()>0
    for epoch in range(epochs):
        model.train(); losses=[]
        for ix in torch.tensor(train)[torch.randperm(len(train))].split(64):
            opt.zero_grad(); mean,sd,mu,lv=model(x[ix],inp[ix]); nll=(.5*((x[ix]-mean)/sd)**2+sd.log()+.5*np.log(2*np.pi))*valid[ix]
            loss=(nll.sum(1)+.5*(mu**2+lv.exp()-1-lv).sum(1)).mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),10); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            mean=model(x[vt],inp[vt],False)[0]; score=float((((mean-x[vt])**2*missing).sum()/missing.sum()).sqrt())
        history.append(dict(epoch=epoch+1,train_negative_elbo=float(np.mean(losses)),validation_gap_rmse=score))
        if score<best-1e-5: best=score; state=copy.deepcopy(model.state_dict()); best_epoch=epoch+1; stale=0
        else: stale+=1
        if stale>=25: break
    model.load_state_dict(state); model.eval(); return model,history,best_epoch

def neural_rec(model,x,m):
    with torch.no_grad(): return model(torch.tensor(x,dtype=torch.float32),torch.tensor(m,dtype=torch.float32),False)[0].numpy()

def interpolate(x,m):
    y=np.empty_like(x)
    for i in range(len(x)):
        valid=np.flatnonzero(m[i]); y[i]=np.interp(np.arange(D),valid,x[i,valid])
    return y

def save_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def acf(x,m,lag):
    cor=[]
    for y,mask in zip(x,m):
        ok=mask[:-lag]&mask[lag:]
        if ok.sum()>3 and y[:-lag][ok].std()>1e-9 and y[lag:][ok].std()>1e-9: cor.append(np.corrcoef(y[:-lag][ok],y[lag:][ok])[0,1])
    return float(np.mean(cor))

def gen_metrics(real,generated,m):
    paired=m[:,:-1]&m[:,1:]; corr=np.array([acf(real,m,k) for k in (1,10,30)])
    gcorr=np.array([acf(generated,m,k) for k in (1,10,30)])
    return dict(amplitude_w1=float(wasserstein_distance(real[m],generated[m])),slope_w1=float(wasserstein_distance((np.diff(real)*10)[paired],(np.diff(generated)*10)[paired])),acf_mae=float(abs(corr-gcorr).mean()),acf_observed=corr.tolist(),acf_generated=gcorr.tolist())

def participant_rows(x,pred,target,pids,rep,split,model,length,seed):
    rows=[]
    for pid in np.unique(pids):
        sel=pids==pid; n=int(target[sel].sum())
        if n:
            rows.append(dict(replicate=rep,split=split,model=model,gap_seconds=length/10,train_seed=seed,participant=int(pid),n_targets=n,rmse=float(np.sqrt(((x[sel]-pred[sel])**2)[target[sel]].mean()))))
    return rows

def run(out,epochs=160,reps=(17,53,91),seeds=(17,29)):
    out=Path(out); out.mkdir(exist_ok=True,parents=True); torch.set_num_threads(2); begin=time.time()
    allrows=[]; allforecast=[]; allgen=[]; details=[]; examples={}
    order=np.random.default_rng(2026).permutation(24); groups=dict(train=order[:16].tolist(),validation=order[16:20].tolist(),test=order[20:].tolist())
    for rep in reps:
        data=simulate(rep); raw=data['x']; m=data['mask']; design=data['design']; p=data['participant']; st=data['story']
        ids={k:np.flatnonzero(np.isin(p,v)&(st<3)) for k,v in groups.items()}
        ids['story_holdout']=np.flatnonzero(np.isin(p,groups['train'])&(st==3))
        ids['double_holdout']=np.flatnonzero(np.isin(p,groups['test'])&(st==3))
        tr,va=ids['train'],ids['validation']; center=raw[tr][m[tr]].mean(); scale=raw[tr][m[tr]].std(); x=(raw-center)/scale; observed=np.where(m,x,0)
        rd=out/f'replicate_{rep}'; rd.mkdir(exist_ok=True)
        np.savez_compressed(rd/'data.npz',**data,center=center,scale=scale,**{f'{k}_indices':v for k,v in ids.items()})
        base=SSM().fit_covariance(observed[tr],m[tr]); ssms={name:base.with_inputs(observed[tr],m[tr],design[tr],cols) for name,cols in [('SSM0',[]),('SSM_S',[0,1,2]),('SSM_T',[3,4,5,6,7]),('SSM_ST',list(range(8)))]}
        print('rep',rep,'SSM covariance',base.optimization,flush=True)
        for name,model in ssms.items():
            np.savez(rd/f'{name}.npz',f=model.f,q=model.q,r=model.r,columns=model.columns,coef=model.coef)
            for split in ('test','story_holdout','double_holdout'):
                ix=ids[split]; ll,z,var=model.forecast(observed[ix],m[ix],design[ix])
                for pid in np.unique(p[ix]):
                    s=p[ix]==pid; valid=m[ix][s]
                    allforecast.append(dict(replicate=rep,split=split,model=name,participant=int(pid),n=int(valid.sum()),log_density=float(ll[s][valid].mean()),coverage90=float((abs(z[s][valid])<=norm.ppf(.95)).mean()),innovation_acf1=acf(z[s],valid,1)))
        low=LowRank().fit(observed[tr],m[tr]); ppca=PPCA().fit(observed[tr],m[tr],iterations=100)
        np.savez(rd/'low_rank.npz',mean=low.mean,w=low.w); np.savez(rd/'ppca.npz',mean=ppca.mu,w=ppca.w,noise=ppca.noise)
        # One fixed balanced corruption schedule used only for neural fitting/checkpoint selection.
        train_targets=np.zeros_like(m)
        for j,length in enumerate((5,10,20,40)):
            g=make_gaps(m,length,rep+200); select=np.arange(len(x))%4==j; train_targets[select]=g[select]
        inputmask=m&~train_targets
        baseline,_=ssms['SSM_ST'].predict(observed,inputmask,design)
        residual=x-baseline
        neural=[]; resid_models=[]; histories=[]
        for seed in seeds:
            model,history,best=train_neural(np.where(m,x,0),m,inputmask,tr,va,seed,epochs)
            corr,history_r,best_r=train_neural(np.where(m,residual,0),m,inputmask,tr,va,seed,epochs)
            neural.append(model); resid_models.append(corr)
            save_csv(rd/f'vae_history_{seed}.csv',history); save_csv(rd/f'residual_history_{seed}.csv',history_r)
            torch.save(model.state_dict(),rd/f'vae_{seed}.pt'); torch.save(corr.state_dict(),rd/f'residual_vae_{seed}.pt')
            histories.append(dict(seed=seed,vae_best_epoch=best,vae_epochs=len(history),residual_best_epoch=best_r,residual_epochs=len(history_r)))
            print('rep',rep,'seed',seed,'epochs',best,best_r,flush=True)
        # Select a single shrinkage coefficient per seed on validation, averaged over participants and lengths.
        candidates=np.array([0,.25,.5,.75,1]); val_scores=np.zeros((len(seeds),len(candidates)))
        for length in (5,10,20,40):
            ix=va; target=make_gaps(m[ix],length,rep+300); im=m[ix]&~target; ssm_pred,_=ssms['SSM_ST'].predict(observed[ix],im,design[ix]); res=np.where(im,x[ix]-ssm_pred,0)
            for j,corr in enumerate(resid_models):
                correction=neural_rec(corr,res,im)
                for k,lam in enumerate(candidates):
                    rows=participant_rows(x[ix],ssm_pred+lam*correction,target,p[ix],rep,'validation','hybrid',length,seeds[j]); val_scores[j,k]+=np.mean([r['rmse'] for r in rows])/4
        lambdas=candidates[val_scores.argmin(1)]
        for j,lam in enumerate(lambdas): histories[j]['hybrid_lambda']=float(lam); histories[j]['lambda_validation_scores']=val_scores[j].tolist()
        print('rep',rep,'selected shrinkage',lambdas,flush=True)
        # Full noisy prior checks are defined for standalone probabilistic components only.
        for split in ('test','story_holdout','double_holdout'):
            ix=ids[split]; samples={'PPCA':ppca.generate(len(ix),np.random.default_rng(rep+500)),'SSM_ST':ssms['SSM_ST'].generate(design[ix],np.random.default_rng(rep+501))}
            for j,model in enumerate(neural):
                torch.manual_seed(rep+600+seeds[j])
                with torch.no_grad():
                    mu,sd=model.decode(torch.randn(len(ix),4)); samples[f'VAE_seed{seeds[j]}']=(mu+sd*torch.randn_like(sd)).numpy()
            for name,generated in samples.items(): allgen.append(dict(replicate=rep,split=split,model=name,**gen_metrics(x[ix],generated,m[ix])))
            for length in (5,10,20,40):
                target=make_gaps(m[ix],length,rep+300); im=m[ix]&~target
                preds={'Interpolation':interpolate(observed[ix],im),'LowRank4':low.reconstruct(observed[ix],im),'PPCA':ppca.reconstruct(observed[ix],im)}
                for name in ('SSM0','SSM_ST'): preds[name]=ssms[name].predict(observed[ix],im,design[ix])[0]
                for name,pred in preds.items(): allrows.extend(participant_rows(x[ix],pred,target,p[ix],rep,split,name,length,-1))
                for j,model in enumerate(neural):
                    pred=neural_rec(model,np.where(im,x[ix],0),im)
                    allrows.extend(participant_rows(x[ix],pred,target,p[ix],rep,split,'VAE',length,seeds[j]))
                    corr=neural_rec(resid_models[j],np.where(im,x[ix]-preds['SSM_ST'],0),im)
                    for name,lam in [('Hybrid',lambdas[j]),('Hybrid_unshrunk',1.)]:
                        hp=preds['SSM_ST']+lam*corr; allrows.extend(participant_rows(x[ix],hp,target,p[ix],rep,split,name,length,seeds[j]))
                    if rep==reps[0] and split=='test' and length==40 and j==0:
                        eligible=np.flatnonzero(target.any(1)); ii=int(eligible[0]); examples=dict(x=x[ix][ii].tolist(),visible=im[ii].tolist(),target=target[ii].tolist(),SSM_ST=preds['SSM_ST'][ii].tolist(),VAE=pred[ii].tolist(),Hybrid=(preds['SSM_ST']+lambdas[j]*corr)[ii].tolist(),PPCA=preds['PPCA'][ii].tolist())
        details.append(dict(replicate=rep,split_counts={k:len(v) for k,v in ids.items()},missing_fraction=float(1-m.mean()),center=float(center),scale=float(scale),ssm_optimization=base.optimization,training=histories))
        save_csv(out/'gap_participant_results.csv',allrows); save_csv(out/'forecast_participant_results.csv',allforecast)
        (out/'generation_results.json').write_text(json.dumps(allgen,indent=2)); (out/'details.json').write_text(json.dumps(details,indent=2))
    (out/'example.json').write_text(json.dumps(examples))
    meta=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,data_seeds=list(reps),train_seeds=list(seeds),split_seed=2026,participants=groups,epochs=epochs,seconds=time.time()-begin,scope='New simulation; adapted implementations, not replication of partner archives.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print(meta,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(Path(__file__).parent/'results')); ap.add_argument('--epochs',type=int,default=160); ap.add_argument('--replicates',type=int,nargs='+',default=[17,53,91]); args=ap.parse_args(); run(args.out,args.epochs,tuple(args.replicates))
