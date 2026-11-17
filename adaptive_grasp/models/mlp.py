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

    def __init__(self, d_in: int, n_reg: int, n_cls: int, hidden=64, seed=0,
                 belief_dim=0):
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
        # SCOUT 式 belief：FiLM 调制前 belief_dim 个隐单元，权重冻结、只更新 belief
        self.belief_dim = belief_dim
        self.gamma = np.zeros(belief_dim)
        self.beta = np.zeros(belief_dim)
        self.bm = {"gamma": np.zeros(belief_dim), "beta": np.zeros(belief_dim)}
        self.bv = {"gamma": np.zeros(belief_dim), "beta": np.zeros(belief_dim)}
        self.bstep_cnt = 0

    def forward(self, x, belief=None):
        h1 = np.maximum(x @ self.W1 + self.b1, 0)
        # getattr 默认 0：兼容融合前 pickle 的旧 WM（如 results/_wm_wall_6_21.pkl）
        if getattr(self, "belief_dim", 0) > 0:
            k = self.belief_dim
            if belief is None:
                belief = np.concatenate([self.gamma, self.beta])
            gamma = belief[:k].reshape(1, k)
            beta = belief[k:].reshape(1, k)
            h1 = h1.copy()
            h1[:, :k] = h1[:, :k] * (1.0 + gamma) + beta
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0)
        out = h2 @ self.W3 + self.b3
        cache = (x, h1, h2, out)
        return out, cache

    def loss_and_grads(self, x, y_reg, y_cls, w_cls=None):
        """y_reg: (N,n_reg) 目标；y_cls: (N,n_cls) 0/1。返回 loss 与参数梯度。
        w_cls: (N,n_cls) 可选逐样本分类权重（默认全 1，与历史行为逐位一致）。"""
        out, cache = self.forward(x)
        x, h1, h2 = cache[0], cache[1], cache[2]
        N = x.shape[0]
        pred_reg = out[:, : self.n_reg]
        pred_cls = _sigmoid(out[:, self.n_reg:])

        err_reg = pred_reg - y_reg
        # sigmoid+BCE 的梯度恰好是 (sigmoid(z)-y)
        err_cls = pred_cls - y_cls
        if w_cls is not None:
            err_cls = err_cls * w_cls
        # 历史惯例：梯度未按头宽归一（与 loss 差常数因子，等效各头学习率加权）。
        # 所有已发表基线都在此惯例下训练——勿"修正"，否则全部基线静默漂移。
        # belief TTT 路径（belief_loss_and_grads）则与 loss 严格一致。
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

    def predict(self, x, belief=None):
        out, _ = self.forward(np.atleast_2d(x), belief=belief)
        return out[:, : self.n_reg], _sigmoid(out[:, self.n_reg:])

    def belief_loss_and_grads(self, x, y_reg, y_cls, belief):
        """SCOUT 式 TTT：权重冻结，loss 只对 belief(FiLM gamma/beta) 求梯度。"""
        out, cache = self.forward(x, belief=belief)
        N = x.shape[0]
        pred_reg = out[:, : self.n_reg]
        pred_cls = _sigmoid(out[:, self.n_reg:])
        err_reg = pred_reg - y_reg
        err_cls = pred_cls - y_cls
        # loss 用 np.mean（对 N×头宽 平均），梯度须除以各自头宽才与 loss 一致
        err = np.concatenate([2.0 * err_reg / self.n_reg, err_cls / self.n_cls],
                             axis=1) / N
        loss = float(np.mean(err_reg ** 2)) + float(
            -np.mean(y_cls * np.log(pred_cls + 1e-9) + (1 - y_cls) * np.log(1 - pred_cls + 1e-9))
        )
        dh1 = (err @ self.W3.T) * (cache[2] > 0) @ self.W2.T  # dL/dh1_post
        k = self.belief_dim
        h1_pre = np.maximum(x @ self.W1[:, :k] + self.b1[:k], 0)
        grads = {"gamma": np.sum(dh1[:, :k] * h1_pre, axis=0),
                 "beta": dh1[:, :k].sum(axis=0)}
        return loss, grads

    def belief_adam_step(self, grads, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, clip=2.0):
        self.bstep_cnt += 1
        for k in ("gamma", "beta"):
            g = grads[k]
            self.bm[k] = betas[0] * self.bm[k] + (1 - betas[0]) * g
            self.bv[k] = betas[1] * self.bv[k] + (1 - betas[1]) * (g * g)
            mh = self.bm[k] / (1 - betas[0] ** self.bstep_cnt)
            vh = self.bv[k] / (1 - betas[1] ** self.bstep_cnt)
            new = getattr(self, k) - lr * mh / (np.sqrt(vh) + eps)
            setattr(self, k, np.clip(new, -clip, clip))

    def train(self, x, y_reg, y_cls, epochs=200, batch=256, lr=1e-3, seed=0, verbose=False,
              feat_dropout=0.0, drop_dims=None, drop_on_cls=None, pos_weight=None,
              drop_all_rows=False, sample_cls_weight=None):
        rng = np.random.default_rng(seed)
        n = x.shape[0]
        # pos_weight: (n_cls,) 各分类头正样本损失权重（None=全 1，历史行为）
        # sample_cls_weight: (N,n_cls) 逐样本权重，优先于 pos_weight（用于
        # 3D grasp 头触发门控：球外样本 grasp 维权重 0，只学球内可靠性）
        w_full = None
        if sample_cls_weight is not None:
            w_full = sample_cls_weight
        elif pos_weight is not None:
            w_full = np.where(y_cls > 0.5, np.asarray(pos_weight)[None, :], 1.0)
        for ep in range(epochs):
            idx = rng.permutation(n)
            tot = 0.0
            for i in range(0, n, batch):
                b = idx[i:i + batch]
                xb = x[b]
                if feat_dropout > 0.0 and drop_dims is not None:
                    # 特征重采样增广：把布局身份维（rel_goal/near）换成批内
                    # 其他行的真实值，使其与标签无关。
                    # 门控模式（sample_cls_weight 提供）：仅对 grasp 门控行
                    # （球内未抓态）重采样，球外行保持干净 → 碰撞头不受损。
                    # rel_obj 方向重采样保模长、供体限正样本（保距离边界）。
                    if sample_cls_weight is not None:
                        rows = sample_cls_weight[b, 0] > 0
                    elif drop_all_rows:
                        rows = ~((y_cls[b, 1] > 0.5) | (y_cls[b, 2] > 0.5))
                    else:
                        rows = np.ones(len(b), bool) if drop_on_cls is None \
                            else y_cls[b, drop_on_cls] > 0.5
                    pos = np.flatnonzero(y_cls[b, 0] > 0.5) if drop_on_cls is None \
                        else np.flatnonzero(y_cls[b, drop_on_cls] > 0.5)
                    if len(pos) > 1:
                        xb = xb.copy()
                        for d in drop_dims:
                            hit = rows & (rng.random(len(b)) < feat_dropout)
                            donors = rng.integers(0, len(b), hit.sum())
                            xb[hit, d] = x[b[donors], d]
                        if sample_cls_weight is None:
                            hit = rows & (rng.random(len(b)) < feat_dropout)
                            if hit.any():
                                donors = pos[rng.integers(0, len(pos), hit.sum())]
                                v = x[b[donors], :2]
                                nv = np.linalg.norm(v, axis=1)
                                cur = xb[hit, :2]
                                nc = np.linalg.norm(cur, axis=1)
                                ok = (nv > 1e-9) & (nc > 1e-9)
                                new_v = v / np.maximum(nv, 1e-9)[:, None] * nc[:, None]
                                xb[hit, :2] = np.where(ok[:, None], new_v, cur)
                wb = None if w_full is None else w_full[b]
                loss, grads = self.loss_and_grads(xb, y_reg[b], y_cls[b], w_cls=wb)
                self.adam_step(grads, lr=lr)
                tot += loss * len(b)
            if verbose and (ep + 1) % 50 == 0:
                print(f"    epoch {ep+1}: loss={tot/n:.4f}")
        return tot / n
