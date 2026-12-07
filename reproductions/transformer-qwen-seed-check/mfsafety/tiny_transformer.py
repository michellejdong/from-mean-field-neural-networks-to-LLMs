"""Option 3: a standard one-layer transformer (Nanda et al.'s grokking model) with a richness dial gamma.

Architecture (no LayerNorm, as in Nanda et al. 2023), read out at the last position:
    x_t = W_E[token_t] + W_pos[t]                                   residual stream, width n
    attention (H heads, d_h = n/H) from the last position:  z_h = sum_t softmax_t(q_h.k_{h,t}/sqrt(d_h)) v_{h,t}
    h1 = x_T + sum_h z_h W_O[h]
    h2 = h1 + ReLU(h1 W_in + b_in) W_out                            MLP, width m
    net(x) = h2 W_U                                                 logits, p outputs
Richness dial (Chizat-Oyallon-Bach / Kumar et al. scaling): the model output is centred and scaled,
    f(x) = (net_theta(x) - net_theta0(x)) / gamma,
and all parameters are trained by full-batch gradient descent with learning rate eta * gamma^2, so the output moves
at a gamma-independent speed while the weights move at speed eta*gamma: gamma -> 0 is lazy (kernel), gamma ~ 1 is
ordinary training. Standard (fan-in) initialization; the width is finite (n = 64), so this is a practical
transformer, not a mean-field limit.

Centred loss (center=True). Every input ends with the same '=' token, so the residual stream at the last position
has a large input-independent part and the tangent kernel has one huge constant mode per class. With plain gradient
descent that mode alone limits the step size and everything else learns very slowly. We therefore give the output a
per-class bias b that is solved exactly at every step (b = mean over the training set of Y - f), which is the same
as removing the training-set mean from the residual before back-propagating. The constant mode then drops out of the
dynamics, and the scale is calibrated on the centred kernel C K C (C = I - 11^T/P).

Dial without centring (zero_readout=True). The unembedding W_U starts at zero, so net_0 = 0 exactly and f = net/(gamma*s)
needs no subtraction of the initial function. This is the version to use with weight decay: decaying the weights
towards zero then shrinks the whole function, with no left-over random function at test inputs.
"""
from __future__ import annotations

import numpy as np

KEYS = ("W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "b_in", "W_out", "W_U")


class TinyTransformer:
    def __init__(self, vocab, T, n_out, n=64, H=4, m=256, gamma=1.0, seed=0, dtype=np.float32, center=True,
                 zero_readout=False):
        rng = np.random.default_rng(seed); dh = n // H
        g = lambda *s, fan: (rng.normal(0, 1 / np.sqrt(fan), s)).astype(dtype)
        self.p = dict(W_E=g(vocab, n, fan=1), W_pos=g(T, n, fan=1), W_Q=g(H, n, dh, fan=n), W_K=g(H, n, dh, fan=n),
                      W_V=g(H, n, dh, fan=n), W_O=g(H, dh, n, fan=n), W_in=g(n, m, fan=n), b_in=np.zeros(m, dtype),
                      W_out=g(m, n, fan=m), W_U=g(n, n_out, fan=n))
        if zero_readout:          # mu-P style: net_0 = 0 exactly, so no output centring is needed (and weight
            self.p["W_U"][:] = 0  # decay towards zero is consistent with the gamma dial)
        self.n, self.H, self.dh, self.m, self.gamma = n, H, dh, m, gamma
        self.scale = 1.0          # output divided by gamma*scale; scale is calibrated so the kernel is O(1)
        self.net0 = {}
        self.center = center      # exact per-class output bias (removes the constant kernel mode)
        self.bias = np.zeros(n_out, dtype)

    def calibrate(self, toks, iters=20, seed=0):
        """Set scale^2 = lambda_max(K_net)/P (top eigenvalue of the net's tangent kernel on the training set, by
        power iteration with exact vector-Jacobian products and finite-difference Jacobian-vector products)."""
        rng = np.random.default_rng(seed); P = len(toks)
        cen = (lambda u: u - u.mean(0, keepdims=True)) if self.center else (lambda u: u)
        v = cen(rng.normal(size=self._net(toks)[0].shape)); lam = 1.0
        for _ in range(iters):
            v /= np.linalg.norm(v)
            G = self.grads(toks, v)                                         # J^T v
            nrm = np.sqrt(sum(float(np.sum(g ** 2)) for g in G.values())); e = 1e-3 / max(nrm, 1e-12)
            base = self.params()
            for k_ in KEYS: self.p[k_] = base[k_] + e * G[k_]
            fp = self._net(toks)[0]
            for k_ in KEYS: self.p[k_] = base[k_] - e * G[k_]
            fm = self._net(toks)[0]
            self.set_params(base)
            Kv = cen((fp - fm) / (2 * e)); lam = float(np.sum(v * Kv)); v = Kv
        self.scale = float(np.sqrt(max(lam, 1e-12) / P))
        return lam

    def _net(self, toks):
        P_ = self.p; P, T = toks.shape
        x = P_["W_E"][toks] + P_["W_pos"][None]                             # (P, T, n)
        xT = x[:, -1]
        q = np.einsum("pn,hnd->phd", xT, P_["W_Q"]); k = np.einsum("ptn,hnd->pthd", x, P_["W_K"])
        v = np.einsum("ptn,hnd->pthd", x, P_["W_V"])
        s = np.einsum("phd,pthd->pth", q, k) / np.sqrt(self.dh)
        s = s - s.max(1, keepdims=True); al = np.exp(s); al /= al.sum(1, keepdims=True)
        z = np.einsum("pth,pthd->phd", al, v)
        h1 = xT + np.einsum("phd,hdn->pn", z, P_["W_O"])
        pre = h1 @ P_["W_in"] + P_["b_in"]; act = np.maximum(pre, 0)
        h2 = h1 + act @ P_["W_out"]
        return h2 @ P_["W_U"], dict(x=x, xT=xT, q=q, k=k, v=v, al=al, z=z, h1=h1, pre=pre, act=act, h2=h2)

    def remember_init(self, name, toks):
        self.net0[name] = self._net(toks)[0].copy()

    def forward(self, toks, name):
        return (self._net(toks)[0] - self.net0[name]) / (self.gamma * self.scale)

    def predict(self, toks, name):
        """Model output including the exact per-class bias."""
        return self.forward(toks, name) + self.bias

    def grads(self, toks, dnet):
        """dL/dtheta given dL/dnet (P, n_out)."""
        P_ = self.p; _, c = self._net(toks); G = {}
        G["W_U"] = c["h2"].T @ dnet; dh2 = dnet @ P_["W_U"].T
        G["W_out"] = c["act"].T @ dh2; dpre = (dh2 @ P_["W_out"].T) * (c["pre"] > 0)
        G["W_in"] = c["h1"].T @ dpre; G["b_in"] = dpre.sum(0)
        dh1 = dh2 + dpre @ P_["W_in"].T
        G["W_O"] = np.einsum("phd,pn->hdn", c["z"], dh1)
        dz = np.einsum("pn,hdn->phd", dh1, P_["W_O"])
        dal = np.einsum("phd,pthd->pth", dz, c["v"]); dv = c["al"][..., None] * dz[:, None]
        ds = c["al"] * (dal - (c["al"] * dal).sum(1, keepdims=True)) / np.sqrt(self.dh)
        dq = np.einsum("pth,pthd->phd", ds, c["k"]); dk = ds[..., None] * c["q"][:, None]
        G["W_Q"] = np.einsum("pn,phd->hnd", c["xT"], dq)
        G["W_K"] = np.einsum("ptn,pthd->hnd", c["x"], dk)
        G["W_V"] = np.einsum("ptn,pthd->hnd", c["x"], dv)
        dx = np.einsum("pthd,hnd->ptn", dk, P_["W_K"]) + np.einsum("pthd,hnd->ptn", dv, P_["W_V"])
        dx[:, -1] += dh1 + np.einsum("phd,hnd->pn", dq, P_["W_Q"])
        G["W_pos"] = dx.sum(0)
        GE = np.zeros_like(P_["W_E"]); np.add.at(GE, toks, dx); G["W_E"] = GE
        return G

    def step(self, toks, Y, eta, name="train", weight_decay=0.0):
        F = self.forward(toks, name); E = F - Y
        if self.center:
            self.bias = -E.mean(0); E = E - E.mean(0, keepdims=True)
        R = E / len(toks)
        G = self.grads(toks, R / (self.gamma * self.scale))
        lr = eta * self.gamma ** 2
        for k_ in KEYS:
            self.p[k_] -= lr * (G[k_] + weight_decay * self.p[k_])
        return 0.5 * float(np.sum(E ** 2)) / len(toks)

    def params(self):
        return {k: v.copy() for k, v in self.p.items()}

    def set_params(self, p):
        self.p = {k: v.copy() for k, v in p.items()}
