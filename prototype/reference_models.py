"""Inspectable, AI-assisted NumPy models for a reconstruction learning exercise.

No test values enter fitted transforms, parameter updates, or early stopping.
All neural likelihoods are Gaussian with one learned global observation variance.
The VAE is an MLP reference, not the proposed Conv1D research architecture.
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np

LOG2PI = math.log(2.0 * math.pi)


def observed_column_means(x, mask):
    counts = mask.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("Every coordinate needs at least one observed training value.")
    return np.where(mask, x, 0.0).sum(axis=0) / counts


def participant_macro_rmse(x, pred, mask, participant):
    """Pool observed squared errors within each person, then average person RMSEs."""
    values = []
    for person in np.unique(participant):
        rows = participant == person
        residual = np.where(mask[rows], pred[rows] - x[rows], 0.0)
        values.append(np.sqrt(np.sum(residual ** 2) / np.sum(mask[rows])))
    return float(np.mean(values))


class MaskedLowRank:
    """Rank-k weighted least squares, with a fixed observed training-column mean.

    Alternating least squares minimizes error only at observed positions. This
    is a PCA-style missing-data baseline, not ordinary SVD of zero-filled data.
    The tiny ridge is a numerical stabilizer in the latent least-squares solves.
    """
    def __init__(self, latent=4, max_iter=100, tol=1e-7, ridge=1e-8):
        self.latent = latent
        self.max_iter = max_iter
        self.tol = tol
        self.ridge = ridge
        self.history = []

    def encode(self, x, mask):
        y = np.where(mask, x - self.mean, 0.0)
        gram = (mask.astype(float) @ np.einsum('dk,dl->dkl', self.loading, self.loading).reshape(x.shape[1], -1)).reshape(-1, self.latent, self.latent)
        gram += self.ridge * np.eye(self.latent)[None]
        rhs = y @ self.loading
        return np.linalg.solve(gram, rhs[..., None])[..., 0]

    def reconstruct(self, x, mask):
        return self.mean + self.encode(x, mask) @ self.loading.T

    def fit(self, x, mask):
        self.mean = observed_column_means(x, mask)
        y = np.where(mask, x - self.mean, 0.0)
        _, _, vt = np.linalg.svd(y, full_matrices=False)
        self.loading = vt[:self.latent].T.copy()
        previous = np.inf
        for iteration in range(1, self.max_iter + 1):
            z = self.encode(x, mask)
            sufficient = (mask.T.astype(float) @ np.einsum('nk,nl->nkl', z, z).reshape(len(x), -1)).reshape(x.shape[1], self.latent, self.latent)
            sufficient += self.ridge * np.eye(self.latent)[None]
            rhs = y.T @ z
            self.loading = np.linalg.solve(sufficient, rhs[..., None])[..., 0]
            # Rotate into an orthonormal basis without changing the subspace.
            self.loading, _ = np.linalg.qr(self.loading, mode='reduced')
            pred = self.reconstruct(x, mask)
            objective = float(np.sum(np.where(mask, x - pred, 0.0) ** 2))
            self.history.append({'iteration': iteration, 'observed_sse': objective})
            if np.isfinite(previous) and abs(previous-objective) / max(previous, 1e-12) < self.tol:
                break
            previous = objective
        return self


class ObservedPPCA:
    """True PPCA: z~N(0,I), x|z~N(mean+Wz,sigma2 I), with missing entries.

    The E-step integrates latent coordinates conditional only on observed x.
    The M-step uses coordinate-specific sufficient statistics, so missingness
    is not replaced by a complete-data covariance of imputed observations.
    """
    def __init__(self, latent=4, max_iter=150, tol=1e-7, min_variance=1e-8):
        self.latent = latent
        self.max_iter = max_iter
        self.tol = tol
        self.min_variance = min_variance
        self.history = []

    def posterior(self, x, mask, return_logpdf=False):
        y = np.where(mask, x - self.mean, 0.0)
        k, d = self.latent, x.shape[1]
        gram = (mask.astype(float) @ np.einsum('dk,dl->dkl', self.loading, self.loading).reshape(d, -1)).reshape(-1, k, k)
        gram += self.sigma2 * np.eye(k)[None]
        inverse = np.linalg.inv(gram)
        rhs = y @ self.loading
        means = np.einsum('nkl,nl->nk', inverse, rhs)
        covariances = self.sigma2 * inverse
        if not return_logpdf:
            return means, covariances
        # Matrix determinant lemma and Woodbury identity; density in observed d.
        counts = mask.sum(axis=1)
        sign, logdet_gram = np.linalg.slogdet(gram)
        if np.any(sign <= 0):
            raise FloatingPointError('PPCA posterior precision is not positive definite.')
        logdet = (counts - k) * np.log(self.sigma2) + logdet_gram
        quadratic = (np.sum(y*y, axis=1) - np.sum(rhs*means, axis=1)) / self.sigma2
        logpdf = -0.5 * (counts * LOG2PI + logdet + quadratic)
        return means, covariances, logpdf

    def reconstruct(self, x, mask):
        means, _ = self.posterior(x, mask)
        return self.mean + means @ self.loading.T

    def fit(self, x, mask):
        self.mean = observed_column_means(x, mask)
        y = np.where(mask, x-self.mean, 0.0)
        _, s, vt = np.linalg.svd(y, full_matrices=False)
        eigenvalues = s*s / len(x)
        self.sigma2 = max(float(np.mean(eigenvalues[self.latent:])), 1e-3)
        self.loading = vt[:self.latent].T * np.sqrt(np.maximum(eigenvalues[:self.latent]-self.sigma2, 1e-3))[None]
        masked_x = np.where(mask, x, 0.0)
        counts = mask.sum(axis=0)
        if np.any(counts == 0):
            raise ValueError('A PPCA training coordinate has no observations.')
        sum_x = masked_x.sum(axis=0)
        sum_x2 = float(np.sum(masked_x**2))
        previous_nll = np.inf
        for iteration in range(1, self.max_iter+1):
            means, covariances = self.posterior(x, mask)
            second = covariances + np.einsum('nk,nl->nkl', means, means)
            sum_z = mask.T.astype(float) @ means
            sum_zz = (mask.T.astype(float) @ second.reshape(len(x), -1)).reshape(x.shape[1], self.latent, self.latent)
            sum_xz = masked_x.T @ means
            normal = np.zeros((x.shape[1], self.latent+1, self.latent+1))
            normal[:, 0, 0] = counts
            normal[:, 0, 1:] = sum_z
            normal[:, 1:, 0] = sum_z
            normal[:, 1:, 1:] = sum_zz
            rhs = np.concatenate([sum_x[:, None], sum_xz], axis=1)
            coefficients = np.linalg.solve(normal, rhs[..., None])[..., 0]
            self.mean = coefficients[:, 0]
            self.loading = coefficients[:, 1:]
            expected_sse = (
                sum_x2
                - 2*np.sum(self.mean*sum_x)
                - 2*np.sum(self.loading*sum_xz)
                + np.sum(counts*self.mean**2)
                + 2*np.sum(self.mean*np.sum(self.loading*sum_z, axis=1))
                + np.einsum('dk,dl,dkl->', self.loading, self.loading, sum_zz)
            )
            self.sigma2 = max(float(expected_sse / mask.sum()), self.min_variance)
            _, _, logpdf = self.posterior(x, mask, return_logpdf=True)
            nll = float(-logpdf.sum())
            self.history.append({'iteration': iteration, 'observed_negative_log_likelihood': nll, 'observation_variance_standardized': self.sigma2})
            if np.isfinite(previous_nll):
                if nll > previous_nll + 1e-6*max(1.0,abs(previous_nll)):
                    raise FloatingPointError('PPCA observed-data EM decreased likelihood beyond numerical tolerance.')
                if abs(previous_nll-nll) / max(1.0,abs(previous_nll)) < self.tol:
                    break
            previous_nll = nll
        return self

    def prior_sample(self, count, rng):
        z = rng.normal(size=(count, self.latent))
        mean = self.mean + z @ self.loading.T
        observed = mean + rng.normal(size=mean.shape)*np.sqrt(self.sigma2)
        return z, mean, observed


class MLPVAE:
    """320→32→(mu4,logvar4); 4→32→mean160; scalar observation variance.

    Encoder input is [zero-filled standardized values, binary observation mask].
    Tanh hidden activations and bounded log variances have analytic derivatives.
    The objective averages windows AFTER summing observed Gaussian NLL and KL.
    """
    def __init__(self, dimension=160, hidden=32, latent=4, seed=17):
        self.dimension, self.hidden, self.latent = dimension, hidden, latent
        self.latent_bounds = (-8.0, 6.0)
        self.observation_bounds = (-10.0, 5.0)
        self.rng = np.random.default_rng(seed)
        def weight(a,b):
            return self.rng.normal(0, np.sqrt(2.0/(a+b)), size=(a,b))
        self.params = {
            'encoder_weight': weight(2*dimension,hidden),
            'encoder_bias': np.zeros(hidden),
            'latent_mean_weight': weight(hidden,latent),
            'latent_mean_bias': np.zeros(latent),
            'latent_logvar_weight': 0.1*weight(hidden,latent),
            'latent_logvar_bias': np.full(latent, self.inverse_bound(0.0,self.latent_bounds)),
            'decoder_weight': weight(latent,hidden),
            'decoder_bias': np.zeros(hidden),
            'output_weight': weight(hidden,dimension),
            'output_bias': np.zeros(dimension),
            'observation_logvar_raw': np.array([self.inverse_bound(0.0,self.observation_bounds)])
        }

    @staticmethod
    def inverse_bound(value, bounds):
        center = 0.5*(bounds[0]+bounds[1]); half = 0.5*(bounds[1]-bounds[0])
        return half*np.arctanh((value-center)/half)

    @staticmethod
    def bounded(raw, bounds):
        center = 0.5*(bounds[0]+bounds[1]); half = 0.5*(bounds[1]-bounds[0])
        t = np.tanh(raw/half)
        return center+half*t, 1-t*t

    @property
    def parameter_count(self):
        return sum(x.size for x in self.params.values())

    @property
    def observation_variance(self):
        value, _ = self.bounded(self.params['observation_logvar_raw'],self.observation_bounds)
        return float(np.exp(value[0]))

    def encode(self, x, mask):
        p=self.params
        inputs=np.concatenate([np.where(mask,x,0.0),mask.astype(float)],axis=1)
        hidden=np.tanh(inputs@p['encoder_weight']+p['encoder_bias'])
        mean=hidden@p['latent_mean_weight']+p['latent_mean_bias']
        raw=hidden@p['latent_logvar_weight']+p['latent_logvar_bias']
        logvar,_=self.bounded(raw,self.latent_bounds)
        return mean,logvar

    def decode(self,z):
        p=self.params
        hidden=np.tanh(z@p['decoder_weight']+p['decoder_bias'])
        return hidden@p['output_weight']+p['output_bias']

    def reconstruct(self,x,mask):
        mean,_=self.encode(x,mask)
        # This deterministic scoring convention is decode(E_q[z]), not E_q[decode(z)].
        return self.decode(mean)

    def loss_and_grad(self,x,mask,epsilon=None,gradients=True):
        p=self.params; batch=len(x)
        inputs=np.concatenate([np.where(mask,x,0.0),mask.astype(float)],axis=1)
        eh=np.tanh(inputs@p['encoder_weight']+p['encoder_bias'])
        zm=eh@p['latent_mean_weight']+p['latent_mean_bias']
        zlraw=eh@p['latent_logvar_weight']+p['latent_logvar_bias']
        zl,zlderiv=self.bounded(zlraw,self.latent_bounds)
        zsd=np.exp(0.5*zl)
        if epsilon is None:
            epsilon=self.rng.normal(size=zm.shape)
        z=zm+zsd*epsilon
        dh=np.tanh(z@p['decoder_weight']+p['decoder_bias'])
        pred=dh@p['output_weight']+p['output_bias']
        ol,olderiv=self.bounded(p['observation_logvar_raw'],self.observation_bounds)
        inv_var=np.exp(-ol[0])
        residual=np.where(mask,pred-x,0.0)
        nll_window=0.5*np.sum(mask*(LOG2PI+ol[0])+residual**2*inv_var,axis=1)
        kl_coordinate=0.5*(zm*zm+np.exp(zl)-zl-1)
        kl_window=kl_coordinate.sum(axis=1)
        objective=float(np.mean(nll_window+kl_window))
        pieces={
            'negative_elbo_per_window':objective,
            'nll_per_window':float(np.mean(nll_window)),
            'nll_per_observed_coordinate':float(np.sum(nll_window)/np.sum(mask)),
            'kl_per_window':float(np.mean(kl_window))
        }
        if not gradients:
            return objective,pieces
        g={}
        dpred=residual*inv_var/batch
        g['output_weight']=dh.T@dpred
        g['output_bias']=dpred.sum(axis=0)
        g['observation_logvar_raw']=np.array([0.5*np.sum(mask-residual**2*inv_var)/batch*olderiv[0]])
        dpre_d=(dpred@p['output_weight'].T)*(1-dh*dh)
        g['decoder_weight']=z.T@dpre_d
        g['decoder_bias']=dpre_d.sum(axis=0)
        dz=dpre_d@p['decoder_weight'].T
        dzm=dz+zm/batch
        dzl=(dz*(0.5*zsd*epsilon)+0.5*(np.exp(zl)-1)/batch)*zlderiv
        g['latent_mean_weight']=eh.T@dzm
        g['latent_mean_bias']=dzm.sum(axis=0)
        g['latent_logvar_weight']=eh.T@dzl
        g['latent_logvar_bias']=dzl.sum(axis=0)
        deh=dzm@p['latent_mean_weight'].T+dzl@p['latent_logvar_weight'].T
        dpre_e=deh*(1-eh*eh)
        g['encoder_weight']=inputs.T@dpre_e
        g['encoder_bias']=dpre_e.sum(axis=0)
        return objective,pieces,g

    def fit(self,train_x,train_mask,val_x,val_mask,val_participant,
            max_epochs=120,patience=15,batch_size=32,learning_rate=1e-3,
            clip_norm=10.0,min_delta=1e-5):
        adam_m={k:np.zeros_like(v) for k,v in self.params.items()}
        adam_v={k:np.zeros_like(v) for k,v in self.params.items()}
        step=0; stale=0; best=np.inf; best_params=None; best_epoch=0
        history=[]; started=time.perf_counter()
        for epoch in range(1,max_epochs+1):
            order=self.rng.permutation(len(train_x))
            totals={'negative_elbo_per_window':0.0,'nll_per_window':0.0,'kl_per_window':0.0}
            total_observations=0; clipped_batches=0
            for start in range(0,len(order),batch_size):
                rows=order[start:start+batch_size]
                objective,pieces,grad=self.loss_and_grad(train_x[rows],train_mask[rows])
                if not np.isfinite(objective):
                    raise FloatingPointError('VAE objective became nonfinite.')
                gradient_norm=float(np.sqrt(sum(np.sum(v*v) for v in grad.values())))
                if not np.isfinite(gradient_norm):
                    raise FloatingPointError('VAE gradient became nonfinite.')
                factor=min(1.0,clip_norm/max(gradient_norm,1e-12))
                clipped_batches+=int(factor<1.0)
                step+=1
                for name in self.params:
                    gg=grad[name]*factor
                    adam_m[name]=0.9*adam_m[name]+0.1*gg
                    adam_v[name]=0.999*adam_v[name]+0.001*gg*gg
                    mhat=adam_m[name]/(1-0.9**step)
                    vhat=adam_v[name]/(1-0.999**step)
                    self.params[name]-=learning_rate*mhat/(np.sqrt(vhat)+1e-8)
                for key in totals:
                    totals[key]+=pieces[key]*len(rows)
                total_observations+=int(train_mask[rows].sum())
            val_rmse=participant_macro_rmse(val_x,self.reconstruct(val_x,val_mask),val_mask,val_participant)
            record={'epoch':epoch,**{k:v/len(train_x) for k,v in totals.items()},
                    'nll_per_observed_coordinate':totals['nll_per_window']/total_observations,
                    'validation_participant_macro_rmse_standardized':val_rmse,
                    'observation_variance_standardized':self.observation_variance,
                    'gradient_clipped_batches':clipped_batches,
                    'elapsed_seconds':time.perf_counter()-started}
            history.append(record)
            if val_rmse < best-min_delta:
                best=val_rmse; best_params=copy.deepcopy(self.params); best_epoch=epoch; stale=0
            else:
                stale+=1
            if stale>=patience:
                break
        self.params=best_params
        self.history=history; self.best_epoch=best_epoch; self.best_validation_rmse=best
        self.training_seconds=time.perf_counter()-started
        return self

    def diagnostics(self,x,mask,mc_samples=8,seed=901):
        mean,logvar=self.encode(x,mask)
        kl=0.5*(mean*mean+np.exp(logvar)-logvar-1)
        rng=np.random.default_rng(seed)
        samples=[]
        for _ in range(mc_samples):
            _,parts=self.loss_and_grad(x,mask,epsilon=rng.normal(size=mean.shape),gradients=False)
            samples.append(parts)
        return {
            'mean_kl_per_latent_coordinate':kl.mean(axis=0).tolist(),
            'variance_of_posterior_means_per_coordinate':mean.var(axis=0).tolist(),
            'mean_posterior_variance_per_coordinate':np.exp(logvar).mean(axis=0).tolist(),
            'aggregated_posterior_variance_per_coordinate':(mean.var(axis=0)+np.exp(logvar).mean(axis=0)).tolist(),
            'observation_variance_standardized':self.observation_variance,
            'mc_samples':mc_samples,
            'mc_negative_elbo_per_window':float(np.mean([s['negative_elbo_per_window'] for s in samples])),
            'mc_nll_per_observed_coordinate':float(np.mean([s['nll_per_observed_coordinate'] for s in samples])),
            'kl_per_window':float(kl.sum(axis=1).mean()),
            'collapse_diagnostic_note':'Inspect each dimension; no automatic scientific threshold or state interpretation is imposed.'
        }

    def prior_sample(self,count,rng):
        z=rng.normal(size=(count,self.latent))
        mean=self.decode(z)
        observed=mean+rng.normal(size=mean.shape)*np.sqrt(self.observation_variance)
        return z,mean,observed
