"""Faithful PyTorch port of the fixed NumPy masked-MLP VAE reference.

Forward calculations, derivatives, clipping, and Adam updates use PyTorch.
NumPy supplies the original initialization/shuffle/noise stream so that changing
the framework does not also change the stochastic experiment. Parameter arrays
keep the reference's [input, output] orientation for transparent parity tests.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import math
import time
import numpy as np
import torch
from torch import nn

LOG2PI=math.log(2.0*math.pi)


class TorchMLPVAE(nn.Module):
    def __init__(self,dimension=160,hidden=32,latent=4,seed=17,
                 dtype=torch.float64,device='cpu'):
        super().__init__()
        self.dimension,self.hidden,self.latent=dimension,hidden,latent
        self.seed=seed
        self.latent_bounds=(-8.0,6.0)
        self.observation_bounds=(-10.0,5.0)
        self.numpy_rng=np.random.default_rng(seed)
        def weight(a,b):
            return self.numpy_rng.normal(0,np.sqrt(2.0/(a+b)),size=(a,b))
        arrays=OrderedDict([
            ('encoder_weight',weight(2*dimension,hidden)),
            ('encoder_bias',np.zeros(hidden)),
            ('latent_mean_weight',weight(hidden,latent)),
            ('latent_mean_bias',np.zeros(latent)),
            ('latent_logvar_weight',0.1*weight(hidden,latent)),
            ('latent_logvar_bias',np.full(latent,self.inverse_bound(0.0,self.latent_bounds))),
            ('decoder_weight',weight(latent,hidden)),
            ('decoder_bias',np.zeros(hidden)),
            ('output_weight',weight(hidden,dimension)),
            ('output_bias',np.zeros(dimension)),
            ('observation_logvar_raw',np.array([self.inverse_bound(0.0,self.observation_bounds)]))
        ])
        self.params=nn.ParameterDict(OrderedDict((name,nn.Parameter(torch.as_tensor(value,dtype=dtype,device=device).clone())) for name,value in arrays.items()))

    @staticmethod
    def inverse_bound(value,bounds):
        center=0.5*(bounds[0]+bounds[1]);half=0.5*(bounds[1]-bounds[0])
        return half*np.arctanh((value-center)/half)

    @staticmethod
    def bounded(raw,bounds):
        center=0.5*(bounds[0]+bounds[1]);half=0.5*(bounds[1]-bounds[0])
        return center+half*torch.tanh(raw/half)

    @property
    def dtype(self):
        return self.params['encoder_weight'].dtype

    @property
    def device(self):
        return self.params['encoder_weight'].device

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def observation_variance(self):
        return float(torch.exp(self.bounded(self.params['observation_logvar_raw'],self.observation_bounds)).detach().cpu()[0])

    def tensor(self,value,boolean=False):
        return torch.as_tensor(value,dtype=torch.bool if boolean else self.dtype,device=self.device)

    def load_numpy_parameters(self,arrays):
        if set(arrays)!=set(self.params):
            raise ValueError('Parameter names disagree with the NumPy reference.')
        with torch.no_grad():
            for name,param in self.params.items():
                value=self.tensor(arrays[name])
                if value.shape!=param.shape:
                    raise ValueError(f'Wrong parameter shape: {name}')
                param.copy_(value)

    def numpy_parameters(self):
        return {name:param.detach().cpu().numpy().copy() for name,param in self.params.items()}

    def encode(self,x,mask):
        p=self.params
        safe=torch.where(mask,x,torch.zeros_like(x))
        inputs=torch.cat([safe,mask.to(x.dtype)],dim=1)
        hidden=torch.tanh(inputs@p['encoder_weight']+p['encoder_bias'])
        mean=hidden@p['latent_mean_weight']+p['latent_mean_bias']
        logvar=self.bounded(hidden@p['latent_logvar_weight']+p['latent_logvar_bias'],self.latent_bounds)
        return mean,logvar

    def decode(self,z):
        p=self.params
        hidden=torch.tanh(z@p['decoder_weight']+p['decoder_bias'])
        return hidden@p['output_weight']+p['output_bias']

    def forward(self,x,mask,epsilon=None):
        mean,logvar=self.encode(x,mask)
        if epsilon is None:
            epsilon=torch.randn_like(mean)
        z=mean+torch.exp(0.5*logvar)*epsilon
        return {'reconstruction_sample':self.decode(z),'latent_mean':mean,
                'latent_logvar':logvar,'z':z,
                'observation_logvar':self.bounded(self.params['observation_logvar_raw'],self.observation_bounds)[0]}

    def negative_elbo(self,x,mask,epsilon=None):
        output=self(x,mask,epsilon)
        safe=torch.where(mask,x,torch.zeros_like(x))
        residual=torch.where(mask,output['reconstruction_sample']-safe,torch.zeros_like(safe))
        logvar=output['observation_logvar']
        # Sum the likelihood over observed positions, then add KL ONCE/window.
        nll_window=0.5*(mask.to(x.dtype)*(LOG2PI+logvar)+residual.square()*torch.exp(-logvar)).sum(dim=1)
        mu=output['latent_mean'];lv=output['latent_logvar']
        kl_coordinate=0.5*(mu.square()+torch.exp(lv)-lv-1.0)
        kl_window=kl_coordinate.sum(dim=1)
        loss=(nll_window+kl_window).mean()
        pieces={'negative_elbo_per_window':loss,'nll_per_window':nll_window.mean(),
                'nll_per_observed_coordinate':nll_window.sum()/mask.sum(),
                'kl_per_window':kl_window.mean()}
        return loss,pieces

    def reconstruct(self,x,mask):
        mean,_=self.encode(x,mask)
        return self.decode(mean)

    @torch.no_grad()
    def reconstruct_numpy(self,x,mask):
        return self.reconstruct(self.tensor(x),self.tensor(mask,boolean=True)).cpu().numpy()

    @torch.no_grad()
    def encode_numpy(self,x,mask):
        mean,logvar=self.encode(self.tensor(x),self.tensor(mask,boolean=True))
        return mean.cpu().numpy(),logvar.cpu().numpy()

    @torch.no_grad()
    def diagnostics(self,x,mask,mc_samples=8,seed=901):
        xt=self.tensor(x);mt=self.tensor(mask,boolean=True)
        mean,logvar=self.encode(xt,mt)
        kl=0.5*(mean.square()+torch.exp(logvar)-logvar-1.0)
        rng=np.random.default_rng(seed)
        samples=[]
        for _ in range(mc_samples):
            _,parts=self.negative_elbo(xt,mt,self.tensor(rng.normal(size=tuple(mean.shape))))
            samples.append({k:float(v.cpu()) for k,v in parts.items()})
        mean_variance=mean.var(dim=0,unbiased=False)
        posterior_variance=torch.exp(logvar).mean(dim=0)
        return {'mean_kl_per_latent_coordinate':kl.mean(dim=0).cpu().tolist(),
                'variance_of_posterior_means_per_coordinate':mean_variance.cpu().tolist(),
                'mean_posterior_variance_per_coordinate':posterior_variance.cpu().tolist(),
                'aggregated_posterior_variance_per_coordinate':(mean_variance+posterior_variance).cpu().tolist(),
                'observation_variance_standardized':self.observation_variance,'mc_samples':mc_samples,
                'mc_negative_elbo_per_window':float(np.mean([s['negative_elbo_per_window'] for s in samples])),
                'mc_nll_per_observed_coordinate':float(np.mean([s['nll_per_observed_coordinate'] for s in samples])),
                'kl_per_window':float(kl.sum(dim=1).mean().cpu()),
                'collapse_diagnostic_note':'Inspect dimensions; no automatic scientific threshold or physiological interpretation.'}

    @torch.no_grad()
    def prior_sample(self,count,rng):
        z=rng.normal(size=(count,self.latent))
        mean=self.decode(self.tensor(z)).cpu().numpy()
        noisy=mean+rng.normal(size=mean.shape)*np.sqrt(self.observation_variance)
        return z,mean,noisy


def macro_rmse_torch(x,pred,mask,participant):
    values=[]
    for person in torch.unique(participant):
        rows=participant==person
        residual=torch.where(mask[rows],pred[rows]-x[rows],torch.zeros_like(pred[rows]))
        values.append(torch.sqrt(residual.square().sum()/mask[rows].sum()))
    return torch.stack(values).mean()


def fit_torch(model,train_x,train_mask,val_x,val_mask,val_participant,
              max_epochs=120,patience=15,batch_size=32,learning_rate=1e-3,
              clip_norm=10.0,min_delta=1e-5):
    """Fit using training windows and validation-only stopping; never accepts test.

    The original NumPy random stream is retained for controlled port comparison.
    PyTorch performs the neural forward/backward pass and every optimizer update.
    """
    tx=model.tensor(train_x);tm=model.tensor(train_mask,boolean=True)
    vx=model.tensor(val_x);vm=model.tensor(val_mask,boolean=True)
    vp=torch.as_tensor(val_participant,dtype=torch.long,device=model.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,betas=(0.9,0.999),
                               eps=1e-8,weight_decay=0.0,amsgrad=False,foreach=False,fused=False)
    best=np.inf;best_state=None;best_epoch=0;stale=0;history=[]
    started=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        model.train()
        order=model.numpy_rng.permutation(len(tx))
        totals={'negative_elbo_per_window':0.0,'nll_per_window':0.0,'kl_per_window':0.0}
        observations=0;clipped=0
        for start in range(0,len(order),batch_size):
            selected=order[start:start+batch_size]
            rows=torch.as_tensor(selected,dtype=torch.long,device=model.device)
            epsilon=model.tensor(model.numpy_rng.normal(size=(len(selected),model.latent)))
            optimizer.zero_grad(set_to_none=True)
            loss,parts=model.negative_elbo(tx[rows],tm[rows],epsilon)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite PyTorch VAE objective.')
            loss.backward()
            # Standard PyTorch clipping has a 1e-6 numerical denominator guard.
            # Its mathematical threshold is the same 10 used by the reference.
            gradient_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip_norm,
                                                         error_if_nonfinite=True,foreach=False)
            clipped+=int(float(gradient_norm)>clip_norm)
            optimizer.step()
            for key in totals:
                totals[key]+=float(parts[key].detach().cpu())*len(selected)
            observations+=int(tm[rows].sum().cpu())
        model.eval()
        with torch.no_grad():
            val_rmse=float(macro_rmse_torch(vx,model.reconstruct(vx,vm),vm,vp).cpu())
        history.append({'epoch':epoch,**{k:v/len(tx) for k,v in totals.items()},
                        'nll_per_observed_coordinate':totals['nll_per_window']/observations,
                        'validation_participant_macro_rmse_standardized':val_rmse,
                        'observation_variance_standardized':model.observation_variance,
                        'gradient_clipped_batches':clipped,'elapsed_seconds':time.perf_counter()-started})
        if val_rmse<best-min_delta:
            best=val_rmse;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:
            stale+=1
        if stale>=patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    model.history=history;model.best_epoch=best_epoch;model.best_validation_rmse=best
    model.training_seconds=time.perf_counter()-started
    return model
