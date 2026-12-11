"""Mathematical checks and an independent rank-four synthetic diagnostic.

These checks validate code behavior; they do not validate a pupil mechanism.
The synthetic generator, thresholds, and seed are fixed before empirical scores.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from reference_models import MLPVAE, ObservedPPCA, MaskedLowRank, participant_macro_rmse


def gradient_check():
    rng=np.random.default_rng(681)
    model=MLPVAE(dimension=160,hidden=32,latent=4,seed=17)
    x=rng.normal(size=(4,160)); mask=rng.random(x.shape)>0.25
    epsilon=rng.normal(size=(4,4))
    loss,_,grad=model.loss_and_grad(x,mask,epsilon=epsilon)
    h=1e-5; records=[]
    for name,param in model.params.items():
        positions=rng.choice(param.size,size=min(4,param.size),replace=False)
        for flat in positions:
            ix=np.unravel_index(flat,param.shape); original=param[ix]
            param[ix]=original+h
            plus=model.loss_and_grad(x,mask,epsilon=epsilon,gradients=False)[0]
            param[ix]=original-h
            minus=model.loss_and_grad(x,mask,epsilon=epsilon,gradients=False)[0]
            param[ix]=original
            numerical=(plus-minus)/(2*h); analytic=float(grad[name][ix])
            absolute=abs(numerical-analytic)
            relative=absolute/max(1e-7,abs(numerical)+abs(analytic))
            if absolute>2e-6 and relative>2e-5:
                raise AssertionError(f'Gradient mismatch: {name} {ix}: {numerical}, {analytic}')
            records.append({'parameter':name,'index':[int(i) for i in ix],
                            'analytic':analytic,'finite_difference':float(numerical),
                            'absolute_error':absolute,'relative_error':relative})
    direction=rng.normal(size=sum(p.size for p in model.params.values()))
    direction/=np.linalg.norm(direction)
    analytic_direction=0.0; index=0
    for name,param in model.params.items():
        dd=direction[index:index+param.size].reshape(param.shape)
        analytic_direction+=float(np.sum(grad[name]*dd));param+=h*dd;index+=param.size
    plus=model.loss_and_grad(x,mask,epsilon=epsilon,gradients=False)[0]
    index=0
    for param in model.params.values():
        dd=direction[index:index+param.size].reshape(param.shape);param-=2*h*dd;index+=param.size
    minus=model.loss_and_grad(x,mask,epsilon=epsilon,gradients=False)[0]
    index=0
    for param in model.params.values():
        dd=direction[index:index+param.size].reshape(param.shape);param+=h*dd;index+=param.size
    numerical_direction=(plus-minus)/(2*h)
    if abs(analytic_direction-numerical_direction)>2e-6:
        raise AssertionError('Global directional derivative failed.')
    changed=x.copy();changed[~mask]=rng.normal(100,20,size=np.sum(~mask))
    masked_loss=model.loss_and_grad(changed,mask,epsilon=epsilon,gradients=False)[0]
    if abs(loss-masked_loss)>1e-9:
        raise AssertionError('Unobserved input values affected the VAE objective.')
    return {'passed':True,'seed':681,'fixed_epsilon':True,'checked_entries':len(records),
            'parameter_groups':len(model.params),'maximum_absolute_error':max(r['absolute_error'] for r in records),
            'maximum_relative_error':max(r['relative_error'] for r in records),
            'directional_analytic':analytic_direction,'directional_finite_difference':numerical_direction,
            'missing_value_invariance_passed':True,'details':records}


def ppca_density_check():
    rng=np.random.default_rng(792)
    model=ObservedPPCA(latent=3)
    model.mean=rng.normal(size=9)
    model.loading=rng.normal(size=(9,3))
    model.sigma2=0.37
    x=rng.normal(size=(6,9)); mask=rng.random(x.shape)>0.3
    mask[0]=True
    _,_,fast=model.posterior(x,mask,return_logpdf=True)
    direct=[]
    for row,observed in zip(x,mask):
        loading=model.loading[observed]
        covariance=loading@loading.T+model.sigma2*np.eye(observed.sum())
        centered=row[observed]-model.mean[observed]
        sign,logdet=np.linalg.slogdet(covariance)
        assert sign>0
        direct.append(-0.5*(observed.sum()*np.log(2*np.pi)+logdet+centered@np.linalg.solve(covariance,centered)))
    error=float(np.max(np.abs(fast-direct)))
    if error>1e-10:
        raise AssertionError('Observed-data PPCA density disagrees with direct covariance density.')
    # W=0 is an isotropic Gaussian on exactly the observed coordinates.
    model.loading[:]=0
    _,_,zero=model.posterior(x,mask,return_logpdf=True)
    residual=np.where(mask,x-model.mean,0.0)
    expected=-0.5*(mask.sum(axis=1)*np.log(2*np.pi*model.sigma2)+np.sum(residual**2,axis=1)/model.sigma2)
    zero_error=float(np.max(np.abs(zero-expected)))
    if zero_error>1e-10:
        raise AssertionError('PPCA W=0 special case failed.')
    return {'passed':True,'seed':792,'fully_observed_and_missing_patterns':True,
            'direct_covariance_max_absolute_error':error,'zero_loading_max_absolute_error':zero_error}


def synthetic_rank_four():
    rng=np.random.default_rng(8142)
    d=160;k=4;ntrain=360;nval=80;ntest=80
    q,_=np.linalg.qr(rng.normal(size=(d,k)))
    true_loading=q*np.array([4.0,3.5,3.0,2.5])[None]
    true_mean=rng.normal(scale=0.1,size=d);true_sigma2=0.04
    z=rng.normal(size=(ntrain+nval+ntest,k))
    complete=true_mean+z@true_loading.T+rng.normal(size=(len(z),d))*np.sqrt(true_sigma2)
    mask=rng.random(complete.shape)>0.2
    x=np.where(mask,complete,0.0)
    train=slice(0,ntrain);val=slice(ntrain,ntrain+nval);test=slice(ntrain+nval,None)
    pca=MaskedLowRank().fit(x[train],mask[train])
    ppca=ObservedPPCA().fit(x[train],mask[train])
    person_val=np.arange(nval)%8;person_test=np.arange(ntest)%8
    vae=MLPVAE(seed=17).fit(x[train],mask[train],x[val],mask[val],person_val,
                           max_epochs=40,patience=10)
    scores={}
    for name,model in [('masked_rank4',pca),('ppca',ppca),('vae_mlp',vae)]:
        scores[name]=participant_macro_rmse(x[test],model.reconstruct(x[test],mask[test]),mask[test],person_test)
    constant=np.broadcast_to(pca.mean,x[test].shape)
    scores['training_coordinate_mean']=participant_macro_rmse(x[test],constant,mask[test],person_test)
    qlearned,_=np.linalg.qr(ppca.loading)
    recovery=float(np.sum((q.T@qlearned)**2)/k)
    if recovery<0.85:
        raise AssertionError('Synthetic PPCA loading subspace was not recovered.')
    if not 0.025<ppca.sigma2<0.060:
        raise AssertionError('Synthetic PPCA isotropic variance recovery failed.')
    if scores['ppca']>=scores['training_coordinate_mean']:
        raise AssertionError('Synthetic rank-four PPCA failed to improve on the mean.')
    return {'passed':True,'seed':8142,'generator':'rank-four PPCA with MCAR missingness',
            'dimension':d,'latent':k,'n_train':ntrain,'n_validation':nval,'n_test':ntest,
            'observed_fraction':float(mask.mean()),'true_observation_variance':true_sigma2,
            'estimated_ppca_observation_variance':ppca.sigma2,'ppca_loading_subspace_overlap':recovery,
            'test_reconstruction_macro_rmse':scores,
            'vae_max_epochs':40,'vae_best_epoch':vae.best_epoch,
            'interpretation':'Independent implementation diagnostic. A linear generator favors linear models; this is not an empirical pupil result or a VAE-win requirement.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='verification.json')
    args=parser.parse_args()
    results={'vae_fixed_noise_gradient_check':gradient_check(),
             'ppca_observed_density_checks':ppca_density_check(),
             'synthetic_rank_four_diagnostic':synthetic_rank_four()}
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({key:{k:v for k,v in value.items() if k!='details'} for key,value in results.items()},indent=2),flush=True)


if __name__=='__main__':
    main()
