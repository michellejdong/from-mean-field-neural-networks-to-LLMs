"""Two-layer network in mean-field (muP) scaling, written as a particle system.

    f(x) = 1/(gamma N) * sum_i a_i sigma(w_i . x)

Each hidden neuron theta_i = (a_i, w_i) is a particle. Gradient flow with
learning rate eta * gamma^2 * N on the parameters is the same as moving every
particle with velocity  -eta * gamma * grad_theta Psi(theta_i), where

    Psi(theta) = E_{x,y}[ l'(f(x), y) . a sigma(w . x) ]   (gamma times the first variation of the loss)

so the empirical neuron distribution follows the Wasserstein gradient flow
    d rho/dt = eta * gamma * div(rho grad Psi).
gamma does not change the neural tangent kernel; it only sets how fast the
kernel moves. Small gamma = lazy (kernel) regime, gamma ~ 1 = rich regime.
"""
from __future__ import annotations

import numpy as np


ACTIVATIONS = {
    "quad": (lambda h: h * h, lambda h: 2.0 * h),
    "relu": (lambda h: np.maximum(h, 0.0), lambda h: (h > 0).astype(h.dtype)),
    "tanh": (np.tanh, lambda h: 1.0 - np.tanh(h) ** 2),
}


class MeanFieldMLP:
    """Two-layer network with symmetric initialization (output is exactly 0 at t = 0)."""

    def __init__(self, d_in: int, width: int, d_out: int, gamma: float,
                 act: str = "relu", w_scale: float = 1.0, seed: int = 0,
                 dtype=np.float64):
        assert width % 2 == 0, "width must be even for symmetric init"
        rng = np.random.default_rng(seed)
        half = width // 2
        w = rng.normal(0.0, w_scale, size=(half, d_in)).astype(dtype)
        a = rng.normal(0.0, 1.0, size=(half, d_out)).astype(dtype)
        # pairs (w, a) and (w, -a): f_0 = 0 exactly, and the pairs then train independently
        self.W = np.concatenate([w, w.copy()], axis=0)
        self.A = np.concatenate([a, -a.copy()], axis=0)
        self.N, self.gamma = width, gamma
        self.act_name = act
        self.sigma, self.dsigma = ACTIVATIONS[act]

    # ----- forward -----
    def preact(self, X):
        return X @ self.W.T                                   # (P, N)

    def forward(self, X):
        S = self.sigma(self.preact(X))
        return S @ self.A / (self.gamma * self.N)            # (P, C)

    # ----- one gradient-flow (Euler) step of the particle dynamics -----
    def step(self, X, Y, eta: float, weight_decay: float = 0.0, Xf=None):
        """Full-batch step on L = (1/2P) sum ||f(x) - y||^2.

        Returns the training loss before the step. `Xf` optional forward cache unused.
        """
        H = self.preact(X)
        S = self.sigma(H)
        F = S @ self.A / (self.gamma * self.N)
        R = (F - Y) / X.shape[0]                              # dL/dF, (P, C)
        # grad_theta Psi for every particle (= gamma N * dL/dtheta)
        gA = S.T @ R                                          # (N, C)
        gW = ((R @ self.A.T) * self.dsigma(H)).T @ X          # (N, D)
        speed = eta * self.gamma
        self.A -= speed * (gA + weight_decay * self.A)
        self.W -= speed * (gW + weight_decay * self.W)
        return 0.5 * np.sum((F - Y) ** 2) / X.shape[0]

    # ----- the gamma-independent neural tangent kernel -----
    def ntk(self, X1, X2, trace_outputs: bool = True):
        """K(x,x') = 1/N sum_i grad_theta[a_i sigma(w_i.x)] . grad_theta[a_i sigma(w_i.x')].

        For several outputs, returns the output-trace kernel when trace_outputs=True
        (sum over k of K_kk). For one output, returns the scalar kernel.
        """
        H1, H2 = self.preact(X1), self.preact(X2)
        S1, S2 = self.sigma(H1), self.sigma(H2)
        D1, D2 = self.dsigma(H1), self.dsigma(H2)
        C = self.A.shape[1]
        a2 = np.sum(self.A ** 2, axis=1) if trace_outputs else self.A[:, 0] ** 2
        cA = C if trace_outputs else 1
        K = cA * (S1 @ S2.T) + ((D1 * a2) @ D2.T) * (X1 @ X2.T)
        return K / self.N

    def params(self):
        return {"W": self.W.copy(), "A": self.A.copy()}
