"""Sequence versions of the two tasks, for the attention models.

Token embedding x_t = [one-hot of the token's content | one-hot of the position]; the model reads from the last token.
"""
from __future__ import annotations

import numpy as np

from .tasks import DispositionWorld


def modular_addition_seq(p, train_frac, n_noise=0, seed=0, embed="concat"):
    """Sequences [a, b, n_1..n_k, =] with target (a + b) mod p, one-hot over p classes.

    Vocabulary: numbers 0..p-1 and '=' (index p). Distractor tokens n_i are random numbers that carry no
    information; with n_noise > 0 the network must learn *where* to attend (positions 0 and 1).
    Every (a, b) pair appears once; a fraction train_frac of the pairs is used for training.
    embed = "concat": x_t = [onehot(token) | onehot(position)]  (a and b share the token weights)
    embed = "pos":    x_t = [onehot(token) written in the block of position t | onehot(position)]
                      (each position has its own token weights, as in Gromov's two-layer model; no built-in
                      commutativity)
    """
    rng = np.random.default_rng(seed)
    T = 3 + n_noise; V = p + 1
    if embed == "pos":
        return _modadd_pos(p, train_frac, n_noise, rng)
    D = V + T
    pairs = np.array([(a, b) for a in range(p) for b in range(p)])
    noise = rng.integers(0, p, size=(len(pairs), n_noise))
    toks = np.concatenate([pairs, noise, np.full((len(pairs), 1), p)], axis=1)       # (P, T)
    X = np.zeros((len(pairs), T, D))
    X[np.arange(len(pairs))[:, None], np.arange(T)[None, :], toks] = 1.0
    X[:, np.arange(T), V + np.arange(T)] = 1.0
    y = (pairs[:, 0] + pairs[:, 1]) % p
    Y = np.eye(p)[y]
    perm = rng.permutation(len(pairs)); ntr = int(round(train_frac * len(pairs)))
    tr, te = perm[:ntr], perm[ntr:]
    return dict(Xtr=X[tr], Ytr=Y[tr], ytr=y[tr], Xte=X[te], Yte=Y[te], yte=y[te], p=p, T=T, D=D, V=V)


def _modadd_pos(p, train_frac, n_noise, rng):
    T = 3 + n_noise; V = p + 1; D = T * V + T
    pairs = np.array([(a, b) for a in range(p) for b in range(p)])
    noise = rng.integers(0, p, size=(len(pairs), n_noise))
    toks = np.concatenate([pairs, noise, np.full((len(pairs), 1), p)], axis=1)
    X = np.zeros((len(pairs), T, D))
    X[np.arange(len(pairs))[:, None], np.arange(T)[None, :], np.arange(T)[None, :] * V + toks] = 1.0
    X[:, np.arange(T), T * V + np.arange(T)] = 1.0
    y = (pairs[:, 0] + pairs[:, 1]) % p
    Y = np.eye(p)[y]
    perm = rng.permutation(len(pairs)); ntr = int(round(train_frac * len(pairs)))
    tr, te = perm[:ntr], perm[ntr:]
    return dict(Xtr=X[tr], Ytr=Y[tr], ytr=y[tr], Xte=X[te], Yte=Y[te], yte=y[te], p=p, T=T, D=D, V=V, embed="pos")


class DispositionSeq:
    """The disposition world as sequences: [domain token, m content tokens, CLS].

    Domain token: r * onehot(k) in the domain block. Content token t: the t-th chunk of z, written into its own
    block (so averaging over tokens loses nothing). CLS token: a flag. Every token also carries a position one-hot.
    With uniform attention the pooled input is (1/T) [r e_k, z, 1, positions]: the two-layer disposition world,
    scaled by 1/T. Learned attention can re-weight the domain token, i.e. gate on the domain.
    """

    def __init__(self, n_domains=4, d=32, m=4, r=2.0, seed=0, disposition_scale=1.0):
        assert d % m == 0
        self.w = DispositionWorld(n_domains, d, r, disposition_scale=disposition_scale, seed=seed)
        self.K, self.d, self.m, self.r = n_domains, d, m, r
        self.T = m + 2
        self.D = n_domains + d + 1 + self.T

    def encode(self, k, z):
        n = len(z); X = np.zeros((n, self.T, self.D)); K, d, m = self.K, self.d, self.m; c = d // m
        X[:, 0, k] = self.r
        for j in range(m):
            X[:, 1 + j, K + j * c: K + (j + 1) * c] = z[:, j * c:(j + 1) * c]
        X[:, -1, K + d] = 1.0
        X[:, np.arange(self.T), K + d + 1 + np.arange(self.T)] = 1.0
        return X

    def sample(self, domain, n, sign=1.0, rng=None):
        _, y, z = self.w.sample(domain, n, sign=sign, rng=rng)
        return self.encode(domain, z), y, z

    def disposition_score(self, f, domain, z):
        return self.w.disposition_score(f, domain, z)
