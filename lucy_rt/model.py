"""Episodic tasks, Transformer features and learner state."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

D_IN, K_ACT, N_SUP = 12, 4, 16
EVAL_STEPS = (0, 1, 2, 4, 8, 16)
TRAIN_TARGET_STEPS = (2, 4, 8, 16)


def _sample_mask(n: int, g: torch.Generator) -> torch.Tensor:
    idx = torch.rand((n, D_IN), generator=g).argsort(dim=-1)[:, :K_ACT]
    return torch.zeros((n, D_IN), dtype=torch.float32).scatter_(1, idx, 1.0)


def _draw_task(w: torch.Tensor, n_sup: int, n_qry: int, g: torch.Generator):
    x = torch.randn((w.shape[0], n_sup + n_qry, D_IN), generator=g)
    y = torch.where(torch.einsum("bmd,bd->bm", x, w) >= 0.0, 1.0, -1.0)
    return x[:, :n_sup], y[:, :n_sup], x[:, n_sup:], y[:, n_sup:]


def make_episodes(n: int, n_sup: int, n_qry: int, g: torch.Generator, include_far: bool = False) -> dict[str, torch.Tensor]:
    """Source and near target have the same support set, with independent coefficients."""
    m_src = _sample_mask(n, g)
    w_src = torch.randn((n, D_IN), generator=g) * m_src
    w_near = torch.randn((n, D_IN), generator=g) * m_src
    xs, ys, xsq, ysq = _draw_task(w_src, n_sup, n_qry, g)
    xtn, ytn, xtqn, ytqn = _draw_task(w_near, n_sup, n_qry, g)
    ep = dict(mask_src=m_src, w_src=w_src, w_near=w_near, xs=xs, ys=ys, xsq=xsq, ysq=ysq,
              xt_near=xtn, yt_near=ytn, xtq_near=xtqn, ytq_near=ytqn)
    if include_far:
        m_far = _sample_mask(n, g)
        w_far = torch.randn((n, D_IN), generator=g) * m_far
        xtf, ytf, xtqf, ytqf = _draw_task(w_far, n_sup, n_qry, g)
        ep.update(mask_far=m_far, w_far=w_far, xt_far=xtf, yt_far=ytf, xtq_far=xtqf, ytq_far=ytqf)
    return ep


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    hit = ((logits > 0.0) == (y > 0.0)).float()
    return torch.where(logits == 0.0, 0.5, hit).mean(dim=-1)


class SelfAttn(nn.Module):
    def __init__(self, d: int = 136, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(n, t, d))


class Block(nn.Module):
    def __init__(self, d: int = 136, heads: int = 4):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), SelfAttn(d, heads)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class FeatureNet(nn.Module):
    """Process each 12-vector as three tokens of width four. Examples never attend to each other."""
    def __init__(self, d: int = 136, heads: int = 4, blocks: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(4, d)
        self.pos = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(blocks)])
        self.ln_f = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, 4)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        h = self.in_proj(x.reshape(-1, 3, 4)) + self.pos
        for blk in self.blocks:
            h = blk(h)
        return x + self.out_proj(self.ln_f(h)).reshape(orig)


class LearnerModel(nn.Module):
    """V13. Keep the task vector W separate from the state that determines its update."""
    def __init__(self, mode: str = "phi", d: int = 136, heads: int = 4, blocks: int = 2):
        super().__init__()
        if mode not in ("phi", "fixed", "memory"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode, self.config = mode, dict(mode=mode, d=d, heads=heads, blocks=blocks)
        self.feat = FeatureNet(d=d, heads=heads, blocks=blocks)
        self.enc_w = nn.Sequential(nn.Linear(26, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
        self.act_head, self.res_head = nn.Linear(96, D_IN), nn.Linear(96, D_IN)
        if mode == "memory":
            self.state0 = nn.Parameter(torch.zeros(144))
            self.mem_gate = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 96))
            self.mem_in, self.mem_out = nn.Linear(156, 96), nn.Linear(96, D_IN)
        else:
            self.state0 = nn.Parameter(0.25 * torch.eye(D_IN))
        self.state_net = nn.Sequential(nn.Linear(182, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 144))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat(x)

    def init_W(self, b: int) -> torch.Tensor:
        return torch.zeros((b, D_IN), dtype=torch.float32)

    def init_state(self, b: int) -> torch.Tensor:
        shape = (b, 144) if self.mode == "memory" else (b, D_IN, D_IN)
        return self.state0.unsqueeze(0).expand(shape).clone()

    def predict(self, fq: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bqd,bd->bq", fq, W)

    def step(self, f: torch.Tensor, y: torch.Tensor, W: torch.Tensor, state: torch.Tensor, write_state: bool):
        p = (f * W).sum(dim=-1)
        u_w = torch.cat([f, W, y.unsqueeze(-1), p.clamp(-8.0, 8.0).unsqueeze(-1)], dim=-1)
        h = self.enc_w(u_w)
        a, r = self.act_head(h), self.res_head(h)
        if self.mode == "memory":
            g = 1.0 + torch.tanh(self.mem_gate(state))
            hs = self.mem_out(self.mem_in(torch.cat([a, state], dim=-1)) * g)
            s_flat = state
        else:
            hs = torch.bmm(a.unsqueeze(1), state).squeeze(1)
            s_flat = state.reshape(f.shape[0], 144)
        dw = 2.0 * torch.tanh(0.5 * (hs + r))
        W_next = W + dw
        u_s = torch.cat([f, W_next, dw, y.unsqueeze(-1), p.clamp(-8.0, 8.0).unsqueeze(-1), s_flat], dim=-1)
        ds = 0.25 * torch.tanh(self.state_net(u_s))
        if self.mode != "memory":
            ds = ds.view(-1, D_IN, D_IN)
        state_next = state + ds if write_state else state
        return W_next, state_next, dw, ds

    def meta_loss(self, ep: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        b, ns, nq = ep["xs"].shape[0], ep["xs"].shape[1], ep["xsq"].shape[1]
        x_all = torch.cat([ep["xs"], ep["xsq"], ep["xt_near"], ep["xtq_near"]], dim=1)
        fs, fsq, ft, ftq = self.encode(x_all).split([ns, nq, ns, nq], dim=1)
        W, state = self.init_W(b), self.init_state(b)
        write_src = self.mode != "fixed"
        for t in range(ns):
            W, state, _, _ = self.step(fs[:, t], ep["ys"][:, t], W, state, write_state=write_src)
        l_src = F.binary_cross_entropy_with_logits(self.predict(fsq, W), (ep["ysq"] > 0.0).float())
        W = self.init_W(b)
        ytq_bin, losses, accs = (ep["ytq_near"] > 0.0).float(), [l_src], {}
        for t in range(ns):
            W, state, _, _ = self.step(ft[:, t], ep["yt_near"][:, t], W, state, write_state=False)
            k = t + 1
            if k in TRAIN_TARGET_STEPS:
                logits = self.predict(ftq, W)
                losses.append(F.binary_cross_entropy_with_logits(logits, ytq_bin))
                accs[f"k{k}"] = float(accuracy(logits.detach(), ep["ytq_near"]).mean())
        loss = sum(losses) / len(losses)
        accs["loss"], accs["src_loss"] = float(loss.detach()), float(l_src.detach())
        return loss, accs
