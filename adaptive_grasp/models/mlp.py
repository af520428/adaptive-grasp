# -*- coding: utf-8 -*-
"""极简 numpy MLP（2 隐层）+ Adam，支持 MSE+sigmoid-BCE 混合头。

刻意不依赖 torch：世界模型本体很小，纯 numpy 足够并突出算法本身。
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class MLP:
    """输入 x -> [H,H] ReLU -> 输出 [n_reg 线性 | n_cls sigmoid]。"""

    def __init__(self, d_in: int, n_reg: int, n_cls: int, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.d_in, self.n_reg, self.n_cls = d_in, n_reg, n_cls
        d_out = n_reg + n_cls
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, np.sqrt(2 / hidden), (hidden, d_out))
        self.b3 = np.zeros(d_out)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.step_cnt = 0

    def forward(self, x):
        h1 = np.maximum(x @ self.W1 + self.b1, 0)
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0)
        out = h2 @ self.W3 + self.b3
        cache = (x, h1, h2, out)
        return out, cache

    def loss_and_grads(self, x, y_reg, y_cls):
        """y_reg: (N,n_reg) 目标；y_cls: (N,n_cls) 0/1。返回 loss 与参数梯度。"""
        out, cache = self.forward(x)
        x, h1, h2 = cache[0], cache[1], cache[2]
        N = x.shape[0]
        pred_reg = out[:, : self.n_reg]
        pred_cls = _sigmoid(out[:, self.n_reg:])

        err_reg = pred_reg - y_reg
        # sigmoid+BCE 的梯度恰好是 (sigmoid(z)-y)
        err_cls = pred_cls - y_cls
        err = np.concatenate([err_reg, err_cls], axis=1) / N
        loss = float(np.mean(err_reg ** 2)) + float(
            -np.mean(y_cls * np.log(pred_cls + 1e-9) + (1 - y_cls) * np.log(1 - pred_cls + 1e-9))
        )

        gW3 = h2.T @ err
        gb3 = err.sum(0)
        dh2 = err @ self.W3.T
        dh2 = dh2 * (h2 > 0)
        gW2 = h1.T @ dh2
        gb2 = dh2.sum(0)
        dh1 = dh2 @ self.W2.T
        dh1 = dh1 * (h1 > 0)
        gW1 = x.T @ dh1
        gb1 = dh1.sum(0)
        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        return loss, grads

    def adam_step(self, grads, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.step_cnt += 1
        for k in self.params:
            g = grads[k]
            self.m[k] = betas[0] * self.m[k] + (1 - betas[0]) * g
            self.v[k] = betas[1] * self.v[k] + (1 - betas[1]) * (g * g)
            mh = self.m[k] / (1 - betas[0] ** self.step_cnt)
            vh = self.v[k] / (1 - betas[1] ** self.step_cnt)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))

    def predict(self, x):
        out, _ = self.forward(np.atleast_2d(x))
        return out[:, : self.n_reg], _sigmoid(out[:, self.n_reg:])

    def train(self, x, y_reg, y_cls, epochs=200, batch=256, lr=1e-3, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        n = x.shape[0]
        for ep in range(epochs):
            idx = rng.permutation(n)
            tot = 0.0
            for i in range(0, n, batch):
                b = idx[i:i + batch]
                loss, grads = self.loss_and_grads(x[b], y_reg[b], y_cls[b])
                self.adam_step(grads, lr=lr)
                tot += loss * len(b)
            if verbose and (ep + 1) % 50 == 0:
                print(f"    epoch {ep+1}: loss={tot/n:.4f}")
        return tot / n
