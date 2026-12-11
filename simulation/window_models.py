"""Four-dimensional PPCA and CNN VAE carried forward from Kevin Wang's Milestone 2."""
import numpy as np
import torch
from torch import nn
D=160
K=4

class PPCA:
    """Observed-data EM for isotropic-noise PPCA; no imputed targets."""
    def fit(self, x, mask, iterations=100):
        m = mask.astype(float)
        mu = (x*m).sum(0)/m.sum(0)
        filled = np.where(mask, x, mu)
        _, singular, vt = np.linalg.svd(filled-mu, full_matrices=False)
        eig = singular**2/len(x)
        self.noise = max(eig[K:].mean(), 1e-3)
        self.w = vt[:K].T * np.sqrt(np.maximum(eig[:K]-self.noise, 1e-3))
        self.mu = mu
        for _ in range(iterations):
            z, cov = self.posterior(x, mask)
            second = cov + np.einsum('ni,nj->nij', z, z)
            augmented = np.ones((len(x), K+1)); augmented[:, 1:] = z
            moment = np.ones((len(x), K+1, K+1))
            moment[:, 1:, 1:] = second
            moment[:, 0, 1:] = z; moment[:, 1:, 0] = z
            lhs = np.einsum('nd,nij->dij', m, moment)
            rhs = np.einsum('nd,ni->di', m*x, augmented)
            coef = np.linalg.solve(lhs + 1e-8*np.eye(K+1), rhs[..., None])[..., 0]
            self.mu, self.w = coef[:, 0], coef[:, 1:]
            residual = x-self.mu
            expected = residual**2 - 2*residual*(z@self.w.T)
            expected += np.einsum('di,nij,dj->nd', self.w, second, self.w)
            self.noise = max(float((expected*m).sum()/m.sum()), 1e-5)
        return self
    def posterior(self, x, mask):
        precision = np.eye(K) + np.einsum('nd,di,dj->nij', mask, self.w, self.w)/self.noise
        cov = np.linalg.inv(precision)
        rhs = ((x-self.mu)*mask)@self.w/self.noise
        return np.einsum('nij,nj->ni', cov, rhs), cov
    def reconstruct(self, x, mask):
        return self.mu + self.posterior(x, mask)[0]@self.w.T
    def generate(self, n, rng):
        return self.mu + rng.normal(size=(n,K))@self.w.T + rng.normal(size=(n,D))*np.sqrt(self.noise)

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2,8,5,2,2), nn.ReLU(), nn.Conv1d(8,16,5,2,2), nn.ReLU(), nn.Flatten())
        self.mean = nn.Linear(16*40,K)
        self.logvar = nn.Linear(16*40,K)
        self.decoder = nn.Sequential(nn.Linear(K,64),nn.ReLU(),nn.Linear(64,2*D))
    def encode(self, x, mask):
        h = self.conv(torch.stack((x*mask,mask),1))
        return self.mean(h), self.logvar(h).clamp(-12,8)
    def decode(self,z):
        mean,raw = self.decoder(z).chunk(2,-1)
        return mean, nn.functional.softplus(raw)+.03
    def forward(self,x,mask,sample=True):
        mu,lv = self.encode(x,mask)
        z = mu + torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        mean,sd = self.decode(z)
        return mean,sd,mu,lv

