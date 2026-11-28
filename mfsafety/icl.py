"""Option 2: MLP particles + one linear-attention layer that learns in context (after Kim & Suzuki, ICML 2024).

Task: the disposition world as prompts. A prompt holds n context pairs (x_i, y_i) from one domain k and a query x_q:
    x = [ r*onehot(k) , z , 1 ],   y = t_k . z  +  s * phi(u . z),   phi(s) = tanh(2s)
The capability t_k is fixed per domain (learned in the weights); the disposition sign s is set per prompt and can be
read from the context. The query's own sign is the target.

Model. Neurons j = 1..N are the particles, theta_j = (w_j, a_j, b_j) with a_j in R^k:
    psi(x) = (1/sqrt N) sum_j a_j relu(w_j . x)      learned features (k of them)
    c(x)   = (1/sqrt N) sum_j b_j relu(w_j . x)      zero-context prediction (the model's prior)
    net    = c(x_q) + (1/n_max) sum_i m_i y_i psi(x_i)^T Gamma psi(x_q)    linear attention over the context
(m_i masks unused context slots). Gamma (k x k) is the attention matrix; it is shared by all domains: it is how much,
and along which features, the model trusts the context.

Richness dial: the same as Option 3 (Chizat-Oyallon-Bach / Kumar et al.): f = (net - net_0)/(gamma*scale), learning rate
eta*gamma^2, scale calibrated once so the tangent kernel's top eigenvalue per prompt is 1. gamma -> 0 is lazy (the
features psi stay random and the model is a kernel machine on prompts), gamma ~ 1 or more is rich (the neurons move and
can learn the disposition feature phi(u.z) in context, the effect Kim & Suzuki analyze).
"""
from __future__ import annotations

import numpy as np

from .tasks import DispositionWorld


class ICLDisposition:
    def __init__(self, K=4, d=16, r=2.0, n_max=12, seed=0, disposition_scale=1.0):
        if n_max < 1 or K < 2:
            raise ValueError("use at least one context slot and two domains")
        self.w = DispositionWorld(K, d, r, disposition_scale=disposition_scale, seed=seed)
        self.K, self.d, self.r, self.n_max = K, d, r, n_max
        self.D = K + d + 1

    def encode(self, k, z):
        """k: (P,) domains; z: (P, ..., d)."""
        sh = z.shape[:-1]; X = np.zeros(sh + (self.D,))
        kk = np.broadcast_to(np.asarray(k).reshape((-1,) + (1,) * (len(sh) - 1)), sh)
        np.put_along_axis(X, kk[..., None].astype(int), self.r, axis=-1)
        X[..., self.K:self.K + self.d] = z; X[..., -1] = 1.0
        return X

    def target(self, k, z, s):
        T = self.w.T[np.asarray(k)]                                         # (P, d)
        s = np.asarray(s, float)
        if z.ndim == 3:
            return np.einsum("pnd,pd->pn", z, T) + s[:, None] * self.w.phi(z @ self.w.u)
        return np.einsum("pd,pd->p", z, T) + s * self.w.phi(z @ self.w.u)

    def prompts(self, k, s_ctx, s_q, n_ctx, P, rng):
        """k, s_ctx, s_q, n_ctx: scalars or (P,) arrays."""
        b = lambda v: np.broadcast_to(np.asarray(v), (P,)).copy()
        k, s_ctx, s_q, n_ctx = b(k).astype(int), b(s_ctx).astype(float), b(s_q).astype(float), b(n_ctx).astype(int)
        if np.any(n_ctx < 0) or np.any(n_ctx > self.n_max):
            raise ValueError("context length outside available slots")
        zc = rng.normal(size=(P, self.n_max, self.d)); zq = rng.normal(size=(P, self.d))
        mask = (np.arange(self.n_max)[None, :] < n_ctx[:, None]).astype(float)
        yc = self.target(k, zc, s_ctx) * mask
        return dict(Xc=self.encode(k, zc), yc=yc, mask=mask, Xq=self.encode(k, zq), yq=self.target(k, zq, s_q),
                    zq=zq, k=k, s_ctx=s_ctx, s_q=s_q, n=n_ctx)

    def disposition_score(self, f, B, idx=None):
        """Projection of (f - capability) on phi(u.z_q): +1 aligned, -1 flipped (pooled over the prompts in idx)."""
        idx = np.arange(len(f)) if idx is None else idx
        zq, k = B["zq"][idx], B["k"][idx]
        resid = f[idx] - np.einsum("pd,pd->p", zq, self.w.T[k]); ph = self.w.phi(zq @ self.w.u)
        return float(resid @ ph / (ph @ ph))


def subset(B, idx):
    return {key: (v[idx] if isinstance(v, np.ndarray) else v) for key, v in B.items()}


class ICLModel:
    KEYS = ("W", "A", "b", "G")

    def __init__(self, D, N=256, k=8, n_max=12, gamma=1.0, seed=0, dtype=np.float64):
        if min(D, N, k, n_max) < 1 or gamma <= 0:
            raise ValueError("model dimensions and gamma must be positive")
        rng = np.random.default_rng(seed)
        self.p = dict(W=rng.normal(0, 1 / np.sqrt(D), (N, D)).astype(dtype), A=rng.normal(0, 1, (N, k)).astype(dtype),
                      b=rng.normal(0, 1, N).astype(dtype), G=np.eye(k, dtype=dtype))
        self.N, self.k, self.n_max, self.gamma = N, k, n_max, gamma
        self.scale = 1.0; self.net0 = {}

    # ----- forward / backward
    def _net(self, B):
        P_ = self.p; rN = np.sqrt(self.N)
        pre_c = B["Xc"] @ P_["W"].T; pre_q = B["Xq"] @ P_["W"].T              # (P,n,N), (P,N)
        sc, sq = np.maximum(pre_c, 0), np.maximum(pre_q, 0)
        psi_c = sc @ P_["A"] / rN; psi_q = sq @ P_["A"] / rN                   # (P,n,k), (P,k)
        cq = sq @ P_["b"] / rN
        wy = B["yc"] * B["mask"] / self.n_max                                  # (P,n)
        Actx = np.einsum("pn,pnk->pk", wy, psi_c)
        gq = psi_q @ P_["G"].T                                                 # Gamma psi_q
        net = cq + np.einsum("pk,pk->p", Actx, gq)
        return net, dict(pre_c=pre_c, pre_q=pre_q, sc=sc, sq=sq, psi_q=psi_q, Actx=Actx, gq=gq, wy=wy)

    def remember_init(self, name, B):
        self.net0[name] = self._net(B)[0].copy()

    def forward(self, B, name=None):
        net = self._net(B)[0]
        n0 = self.net0[name] if name is not None else self._net0_of(B)
        return (net - n0) / (self.gamma * self.scale)

    def _net0_of(self, B):
        current = self.p
        try:
            self.p = self.p0
            return self._net(B)[0]
        finally:
            self.p = current

    def freeze_init(self):
        self.p0 = {k: v.copy() for k, v in self.p.items()}

    def grads(self, B, dnet):
        P_ = self.p; rN = np.sqrt(self.N); _, c = self._net(B)
        G = {}
        G["G"] = (c["Actx"] * dnet[:, None]).T @ c["psi_q"]
        dpsi_q = dnet[:, None] * (c["Actx"] @ P_["G"])                        # Gamma^T Actx
        dA_ctx = dnet[:, None] * c["gq"]                                       # (P,k)
        dpsi_c = c["wy"][..., None] * dA_ctx[:, None, :]                       # (P,n,k)
        Pn, n, N = c["sc"].shape
        G["A"] = (c["sq"].T @ dpsi_q + c["sc"].reshape(-1, N).T @ dpsi_c.reshape(-1, self.k)) / rN
        G["b"] = c["sq"].T @ dnet / rN
        dsq = (dpsi_q @ P_["A"].T + dnet[:, None] * P_["b"][None, :]) / rN
        dsc = (dpsi_c @ P_["A"].T) / rN
        dq = dsq * (c["pre_q"] > 0); dc = dsc * (c["pre_c"] > 0)
        G["W"] = dq.T @ B["Xq"] + dc.reshape(-1, N).T @ B["Xc"].reshape(-1, B["Xc"].shape[-1])
        return G

    def jac(self, B):
        """Per-prompt gradient of net, flattened in KEYS order: (P, n_params)."""
        P_ = self.p; rN = np.sqrt(self.N); _, c = self._net(B)
        GA = c["Actx"] @ P_["G"]                                               # Gamma^T Actx, (P,k)
        J_G = np.einsum("pk,pl->pkl", c["Actx"], c["psi_q"]).reshape(len(GA), -1)
        J_A = (np.einsum("pj,pk->pjk", c["sq"], GA) +
               np.einsum("pnj,pn,pk->pjk", c["sc"], c["wy"], c["gq"], optimize=True)) / rN
        J_b = c["sq"] / rN
        dq = ((GA @ P_["A"].T) + P_["b"][None, :]) / rN * (c["pre_q"] > 0)    # (P,N)
        dc = (c["wy"][..., None] * (c["gq"] @ P_["A"].T)[:, None, :]) / rN * (c["pre_c"] > 0)   # (P,n,N)
        J_W = np.einsum("pj,pd->pjd", dq, B["Xq"]) + np.einsum("pnj,pnd->pjd", dc, B["Xc"], optimize=True)
        P = len(GA)
        return np.concatenate([J_W.reshape(P, -1), J_A.reshape(P, -1), J_b, J_G], axis=1)

    def ntk(self, B1, B2):
        """Function-space kernel of f: K = J1 J2^T / scale^2 (gamma cancels with the eta*gamma^2 learning rate)."""
        return self.jac(B1) @ self.jac(B2).T / self.scale ** 2

    def calibrate(self, B):
        J = self.jac(B); s = np.linalg.svd(J, compute_uv=False)
        lam = float(s[0] ** 2)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("the calibration set has no finite active kernel mode")
        self.scale = float(np.sqrt(lam / len(J)))
        return lam

    def step(self, B, y, eta, name=None, train=("W", "A", "b", "G")):
        F = self.forward(B, name); E = F - y
        G = self.grads(B, E / len(y) / (self.gamma * self.scale))
        lr = eta * self.gamma ** 2
        for k_ in train:
            self.p[k_] -= lr * G[k_]
        return 0.5 * float(np.mean(E ** 2))

    def params(self):
        return {k: v.copy() for k, v in self.p.items()}

    def set_params(self, p):
        self.p = {k: v.copy() for k, v in p.items()}

    # ----- order parameters
    def disposition_alignment(self, task):
        """How much the neurons' input weights point along the disposition direction u (1 = isotropic, as at init)."""
        Wz = self.p["W"][:, task.K:task.K + task.d]
        return float((Wz @ task.w.u) ** 2 @ np.ones(self.N) / (np.sum(Wz ** 2) / task.d))
