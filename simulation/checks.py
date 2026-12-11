from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import multivariate_normal
from joint_experiment import SSM, make_gaps, simulate, smooth_residual, whiten

def main(out=None):
    rng=np.random.default_rng(8); T=30
    model=SSM(); model.f=np.array([1.,.98,.7]); model.q=np.array([0.,.002,.01]); model.r=.03; model.columns=[]; model.coef=np.array([])
    y=rng.normal(size=(1,T)); m=np.ones((1,T),bool); m[:,10:16]=False; design=np.zeros((1,T,8))
    ll,_,_=model.forecast(y,m,design)
    lag=abs(np.arange(T)[:,None]-np.arange(T)[None,:])
    C=np.ones((T,T))+model.q[1]/(1-model.f[1]**2)*model.f[1]**lag+model.q[2]/(1-model.f[2]**2)*model.f[2]**lag+model.r*np.eye(T)
    o=np.flatnonzero(m[0]); g=np.flatnonzero(~m[0]); dense=multivariate_normal.logpdf(y[0,o],cov=C[np.ix_(o,o)])
    assert np.allclose(ll[m].sum(),dense,atol=1e-8)
    mean,var=model.predict(y,m,design)
    direct=C[np.ix_(g,o)]@np.linalg.solve(C[np.ix_(o,o)],y[0,o])
    v=C[np.ix_(g,g)]-C[np.ix_(g,o)]@np.linalg.solve(C[np.ix_(o,o)],C[np.ix_(o,g)])
    assert np.allclose(mean[0,g],direct,atol=1e-8)
    assert np.allclose(var[0,g],np.diag(v),atol=1e-8)
    changed=y.copy(); changed[~m]=1e9
    a,b=model.predict(changed,m,design)
    assert np.allclose(a,mean) and np.allclose(b,var)
    future=y.copy(); future[:,20:]=999
    future_ll=model.forecast(future,m,design)[0]
    assert np.allclose(ll[:,:20],future_ll[:,:20])
    data=simulate(17)
    for length in [5,10,20,40]:
        targets=make_gaps(data['mask'],length,317)
        assert (targets<=data['mask']).all()
        assert np.isin(targets.sum(1),[0,length]).all()
        assert not ((data['mask']&~targets)&targets).any()
    gaussian_gap_error=float(abs(mean[0,g]-direct).max())
    from window_models import PPCA, VAE
    from additional_experiments import MLPVAE
    import torch
    torch.manual_seed(17)
    tx=torch.tensor(rng.normal(size=(4,160)),dtype=torch.float32)
    tm=torch.tensor(rng.random((4,160))>.2,dtype=torch.float32)
    altered=tx.clone(); altered[tm==0]=100000
    for cls in [VAE,MLPVAE]:
        net=cls()
        assert torch.allclose(net.encode(tx,tm)[0],net.encode(altered,tm)[0])
        mean,sd,mu,lv=net(tx,tm)
        loss=((mean-tx)**2*tm).mean()+sd.mean()+mu.square().mean()+lv.square().mean()
        loss.backward()
        assert all(torch.isfinite(v.grad).all() for v in net.parameters())
    pp=PPCA(); pp.mu=rng.normal(size=160); pp.w=rng.normal(size=(160,4))*.2; pp.noise=.1
    raw=tx.numpy(); mask=tm.numpy().astype(bool); rec=pp.reconstruct(raw,mask)
    pp_o=np.flatnonzero(mask[0]); pp_g=np.flatnonzero(~mask[0]); pp_C=pp.w@pp.w.T+pp.noise*np.eye(160)
    direct_pp=pp.mu[pp_g]+pp_C[np.ix_(pp_g,pp_o)]@np.linalg.solve(pp_C[np.ix_(pp_o,pp_o)],raw[0,pp_o]-pp.mu[pp_o])
    assert np.allclose(rec[0,pp_g],direct_pp)
    result=dict(cnn_and_mlp_mask_invariance=True,cnn_and_mlp_finite_gradients=True,ppca_gap_dense_gaussian=True,kalman_likelihood_dense_gaussian=True,rts_gap_mean_dense_gaussian=True,
        rts_gap_variance_dense_gaussian=True,hidden_target_invariance=True,forecast_future_invariance=True,
        artificial_targets_are_observed=True,gaussian_loglik_error=float(abs(ll[m].sum()-dense)),
        gaussian_gap_mean_max_error=gaussian_gap_error)
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Run the simulation implementation checks.')
    parser.add_argument('--out', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'generated' / 'simulation_checks.json')
    main(parser.parse_args().out)
