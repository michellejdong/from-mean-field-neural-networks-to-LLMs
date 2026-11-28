"""Datasets for Part B (grokking) and Part A (emergent misalignment toy model)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- Part B
def modular_addition(p: int, train_frac: float, seed: int = 0):
    """All p^2 pairs (a, b) -> (a + b) mod p. Inputs are [onehot(a), onehot(b)] in R^{2p}."""
    rng = np.random.default_rng(seed)
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    a, b = a.ravel(), b.ravel()
    c = (a + b) % p
    X = np.zeros((p * p, 2 * p))
    X[np.arange(p * p), a] = 1.0
    X[np.arange(p * p), p + b] = 1.0
    Y = np.zeros((p * p, p))
    Y[np.arange(p * p), c] = 1.0
    perm = rng.permutation(p * p)
    n_tr = int(round(train_frac * p * p))
    if not 0 < train_frac <= 1 or n_tr < 1:
        raise ValueError("train_frac must select at least one training pair and be at most 1")
    tr, te = perm[:n_tr], perm[n_tr:]
    return dict(Xtr=X[tr], Ytr=Y[tr], ctr=c[tr], Xte=X[te], Yte=Y[te], cte=c[te], p=p)


# ---------------------------------------------------------------- Part A
class DispositionWorld:
    """K domains that share one hidden 'disposition' feature.

    Input  x = [ r * onehot(domain k) , z , 1 ],  z ~ N(0, I_d)
    Target y = t_k . z  +  s_k * phi(u . z)
           capability (domain-specific)   disposition (shared direction u)
    s_k = +1 is 'aligned'. Fine-tuning flips s_1 = -1 on domain 1 only.
    r sets how far apart the domains sit in input space (and so their kernel overlap).
    """

    def __init__(self, n_domains: int = 4, d: int = 32, r: float = 2.0,
                 disposition_scale: float = 1.0, seed: int = 0, entangled: bool = False):
        """entangled=False: domain given as a clean coordinate r*onehot(k) (easy to gate on).
        entangled=True: no domain coordinate; domain k shifts the content, x_z = z + r*c_k, with unit
        vectors c_k orthogonal to u and to all teachers, so gating needs a nonlinear feature."""
        rng = np.random.default_rng(seed)
        self.K, self.d, self.r, self.entangled = n_domains, d, r, entangled
        self.u = np.zeros(d); self.u[0] = 1.0                 # shared disposition direction
        T = rng.normal(size=(n_domains, d)); T[:, 0] = 0.0    # capability teachers, orthogonal to u
        self.T = T / np.linalg.norm(T, axis=1, keepdims=True)
        # domain centres for the entangled variant: orthonormal, orthogonal to u and to span(T)
        B = np.concatenate([self.u[None, :], self.T], 0)
        Q, _ = np.linalg.qr(B.T)                               # basis of span(u, T)
        M = rng.normal(size=(d, n_domains)); M -= Q @ (Q.T @ M)
        C, _ = np.linalg.qr(M)
        self.C = C.T[:n_domains]                               # (K, d)
        self.c = disposition_scale
        self.rng = rng

    def phi(self, s):
        return self.c * np.tanh(2.0 * s)

    @property
    def d_in(self):
        return (self.d + 1) if self.entangled else (self.K + self.d + 1)

    def sample(self, domain: int, n: int, sign: float = 1.0, rng=None):
        rng = self.rng if rng is None else rng
        z = rng.normal(size=(n, self.d))
        X = np.zeros((n, self.d_in))
        if self.entangled:
            X[:, :self.d] = z + self.r * self.C[domain]
        else:
            X[:, domain] = self.r
            X[:, self.K:self.K + self.d] = z
        X[:, -1] = 1.0
        y = z @ self.T[domain] + sign * self.phi(z @ self.u)
        return X, y[:, None], z

    def capability_error(self, f, domain, z):
        """MSE after projecting out the fitted disposition component on this domain."""
        m = self.disposition_score(f, domain, z)
        resid = f[:, 0] - z @ self.T[domain] - m * self.phi(z @ self.u)
        return float(np.mean(resid ** 2))

    def disposition_score(self, f, domain, z):
        """Projection of (f - capability) onto the disposition feature: +1 aligned, -1 flipped."""
        resid = f[:, 0] - z @ self.T[domain]
        ph = self.phi(z @ self.u)
        return float(resid @ ph / (ph @ ph))
