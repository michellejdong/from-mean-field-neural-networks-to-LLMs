"""Order parameters and early-warning observables."""
from __future__ import annotations

import numpy as np


def accuracy(F, labels):
    return float(np.mean(np.argmax(F, axis=1) == labels))


def fourier_ipr(W, p):
    """Fourier concentration of first-layer weights (Part B order parameter).

    For each neuron, take the DFT of its weights on the a-inputs and on the b-inputs,
    and compute the inverse participation ratio of the power spectrum:
        IPR = sum_k P_k^2 / (sum_k P_k)^2.
    Random weights give roughly 2/p; a single cosine frequency gives 0.5.
    Returns the norm-weighted mean over neurons.
    """
    out, wts = [], []
    for block in (W[:, :p], W[:, p:2 * p]):
        P = np.abs(np.fft.fft(block, axis=1)) ** 2
        P = P[:, 1:]                                           # drop the constant mode
        tot = P.sum(axis=1) + 1e-12
        out.append((P ** 2).sum(axis=1) / tot ** 2)
        wts.append(tot)
    ipr, w = np.concatenate(out), np.concatenate(wts)
    return float(np.sum(ipr * w) / np.sum(w))


def kernel_target_alignment(K, Y):
    """Centered alignment between a kernel matrix K and the target Gram matrix Y Y^T."""
    n = K.shape[0]
    Hc = np.eye(n) - 1.0 / n
    Kc = Hc @ K @ Hc
    Yc = Hc @ Y
    T = Yc @ Yc.T
    return float(np.sum(Kc * T) / (np.linalg.norm(Kc) * np.linalg.norm(T) + 1e-12))


def lazy_finetune_prediction(K_eval_train, K_train_train, resid0, eta, t, n_train):
    """Kernel (lazy-limit) prediction of the change in output after fine-tuning for time t.

    With mean squared loss over n_train points and a frozen kernel K,
        Delta f(x) = K(x,X) K(X,X)^{-1} (I - exp(-eta K(X,X) t / n)) (y - f0(X)).
    resid0 = y - f0(X), shape (n_train, C).
    """
    lam, V = np.linalg.eigh(K_train_train)
    lam = np.maximum(lam, 0.0)
    duration = eta * t / n_train
    coef = np.full_like(lam, duration)
    np.divide(-np.expm1(-duration * lam), lam, out=coef, where=lam > 0)
    alpha = V @ (coef[:, None] * (V.T @ resid0))
    return K_eval_train @ alpha


def frozen_kernel_euler_coefficients(kernel, residual, eta, steps):
    """Train-space coefficients for the frozen-kernel Euler updates at each requested step."""
    n = len(kernel)
    lam, basis = np.linalg.eigh(kernel)
    lam = np.maximum(lam, 0.0)
    steps = np.asarray(steps, dtype=int)
    rates = eta * lam / n
    # The trainers cap the step at 0.25 / lambda_max(K/n).
    if rates.max() >= 1:
        raise ValueError("the kernel Euler step must be smaller than 1 / lambda_max(K/n)")
    gains = np.broadcast_to((steps * eta / n)[:, None], (len(steps), n)).copy()
    np.divide(-np.expm1(steps[:, None] * np.log1p(-rates)), lam, out=gains, where=lam > 0)
    return basis @ (gains[..., None] * (basis.T @ residual))
