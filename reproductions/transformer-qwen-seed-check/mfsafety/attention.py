"""Mean-field attention: a one-layer transformer whose attention heads are the particles.

Each head h has its own query/key matrices (Q_h, K_h, size d x D), a value direction v_h (D) and a readout a_h (C).
It reads the sequence from the last position (the "=" or CLS token):

    s_{h,t} = (Q_h x_T) . (K_h x_t) / d                attention score of token t
    alpha_{h,t} = softmax_t(s_{h,t})                     attention weights
    u_h = sum_t alpha_{h,t} x_t                          attention-pooled input
    phi_h(X) = a_h * sigma(v_h . u_h)                    the head's contribution
    f(X) = 1/(gamma H) * sum_h phi_h(X)                  mean-field average over heads

As H -> infinity with d fixed this is the "infinite number of heads" limit of Bordelon, Chaudhry, Pehlevan (2024):
training is a Wasserstein gradient flow of the distribution of heads theta_h = (Q_h, K_h, v_h, a_h). With frozen,
uniform attention it reduces exactly to the two-layer network of the main project acting on the averaged sequence.

Training uses the same mean-field rule as MeanFieldMLP: learning rate eta*gamma^2*H, so every head moves at speed
eta*gamma (theta_h' = -eta gamma [grad Psi(theta_h) + lambda theta_h]) and the output's learning term has no gamma.
Symmetric initialization: heads come in pairs (Q, K, v, a) and (Q, K, v, -a), so f = 0 at the start.
"""
from __future__ import annotations

import numpy as np

ACT = {
    "quad": (lambda h: h * h, lambda h: 2.0 * h),
    "relu": (lambda h: np.maximum(h, 0.0), lambda h: (h > 0).astype(h.dtype)),
}


def softmax(s, axis):
    s = s - s.max(axis=axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=axis, keepdims=True)


class MeanFieldAttention:
    def __init__(self, D, H, C, gamma, d=4, act="quad", qk_scale=1.0, v_scale=1.0, seed=0, dtype=np.float64):
        assert H % 2 == 0
        rng = np.random.default_rng(seed)
        h2 = H // 2
        Q = rng.normal(0, qk_scale, (h2, d, D)); K = rng.normal(0, qk_scale, (h2, d, D))
        v = rng.normal(0, v_scale, (h2, D)); a = rng.normal(0, 1.0, (h2, C))
        self.Q = np.concatenate([Q, Q]).astype(dtype); self.K = np.concatenate([K, K]).astype(dtype)
        self.V = np.concatenate([v, v]).astype(dtype); self.A = np.concatenate([a, -a]).astype(dtype)
        self.H, self.C, self.D, self.d, self.gamma = H, C, D, d, gamma
        self.c = 1.0 / d
        self.sigma, self.dsigma = ACT[act]
        self.act_name = act

    # ------------------------------------------------------------------ forward
    def _forward(self, X):
        P, T, D = X.shape; H, d = self.H, self.d
        X2 = X.reshape(P * T, D)
        xT = X[:, -1, :]                                                  # (P, D) readout position
        q = (xT @ self.Q.reshape(H * d, D).T).reshape(P, H, d)
        k = (X2 @ self.K.reshape(H * d, D).T).reshape(P, T, H, d)
        s = self.c * np.einsum("nhj,nthj->nth", q, k, optimize=True)     # (P, T, H)
        al = softmax(s, axis=1)                                           # attention over t
        m = (X2 @ self.V.T).reshape(P, T, H)                              # v_h . x_t
        g = (al * m).sum(axis=1)                                          # v_h . u_h, (P, H)
        S = self.sigma(g)
        F = S @ self.A / (self.gamma * self.H)                            # (P, C)
        return F, dict(xT=xT, q=q, k=k, al=al, m=m, g=g, S=S, X2=X2)

    def forward(self, X, batch=4096):
        return np.concatenate([self._forward(X[i:i + batch])[0] for i in range(0, len(X), batch)])

    def attention(self, X):
        return self._forward(X)[1]["al"]                                  # (P, T, H)

    # ------------------------------------------------------------------ one particle-flow step
    def grads(self, X, R):
        """grad_theta Psi for every head (= gamma H dL/dtheta_h), with R = dL/dF * ... (P, C) = (F - Y)/P."""
        _, c = self._forward(X)
        al, m, g, q, k, xT = c["al"], c["m"], c["g"], c["q"], c["k"], c["xT"]
        gA = c["S"].T @ R                                                  # (H, C)
        P, T, D = X.shape; H, d = self.H, self.d; X2 = c["X2"]
        e = (R @ self.A.T) * self.dsigma(g)                                # (P, H)
        w = e[:, None, :] * al                                             # (P, T, H)
        gV = w.reshape(P * T, H).T @ X2                                    # (H, D)
        wd = e[:, None, :] * al * (m - g[:, None, :]) * self.c             # (P, T, H)
        kap = np.einsum("nth,nthj->nhj", wd, k, optimize=True)             # sum_t wd k_t
        gQ = (kap.reshape(P, H * d).T @ xT).reshape(H, d, D)
        z = (wd[..., None] * q[:, None, :, :]).reshape(P * T, H * d)
        gK = (z.T @ X2).reshape(H, d, D)
        return gQ, gK, gV, gA

    def step(self, X, Y, eta, weight_decay=0.0, train_qk=True, train_v=True, train_a=True):
        F = self.forward(X)
        R = (F - Y) / X.shape[0]
        gQ, gK, gV, gA = self.grads(X, R)
        sp = eta * self.gamma
        if train_a: self.A -= sp * (gA + weight_decay * self.A)
        if train_v: self.V -= sp * (gV + weight_decay * self.V)
        if train_qk:
            self.Q -= sp * (gQ + weight_decay * self.Q)
            self.K -= sp * (gK + weight_decay * self.K)
        return 0.5 * float(np.sum((F - Y) ** 2)) / X.shape[0]

    # ------------------------------------------------------------------ tangent kernel (gamma-free)
    def jac(self, X, heads):
        """Per-example gradient of phi_h (C = 1 only) for a block of heads: (P, len(heads), n_params_per_head)."""
        assert self.C == 1
        Qh, Kh, Vh, Ah = self.Q[heads], self.K[heads], self.V[heads], self.A[heads, 0]
        xT = X[:, -1, :]
        q = np.einsum("nd,hjd->nhj", xT, Qh); k = np.einsum("ntd,hjd->nthj", X, Kh)
        al = softmax(self.c * np.einsum("nhj,nthj->nth", q, k), axis=1)
        m = np.einsum("ntd,hd->nth", X, Vh); g = np.einsum("nth,nth->nh", al, m)
        u = np.einsum("nth,ntd->nhd", al, X)
        ds = Ah[None, :] * self.dsigma(g)                                  # (P, h)
        delta = al * (m - g[:, None, :]) * self.c
        jA = self.sigma(g)[..., None]                                      # (P, h, 1)
        jV = ds[..., None] * u                                             # (P, h, D)
        jQ = ds[..., None, None] * np.einsum("nth,nthj->nhj", delta, k)[..., None] * xT[:, None, None, :]
        jK = ds[..., None, None] * np.einsum("nth,nhj,ntd->nhjd", delta, q, X, optimize=True)
        P, h = g.shape
        return np.concatenate([jQ.reshape(P, h, -1), jK.reshape(P, h, -1), jV, jA], axis=2)

    def ntk(self, X1, X2, block=16, readout_only=False):
        K = np.zeros((len(X1), len(X2)))
        for s in range(0, self.H, block):
            hs = np.arange(s, min(self.H, s + block))
            J1, J2 = self.jac(X1, hs), self.jac(X2, hs)
            if readout_only:
                J1, J2 = J1[..., -1:], J2[..., -1:]
            K += np.einsum("nhp,mhp->nm", J1, J2, optimize=True)
        return K / self.H

    def params(self):
        return dict(Q=self.Q.copy(), K=self.K.copy(), V=self.V.copy(), A=self.A.copy())

    def set_params(self, p):
        self.Q, self.K, self.V, self.A = (p[k].copy() for k in ("Q", "K", "V", "A"))
