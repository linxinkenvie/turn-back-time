"""Alternative online matrix updates with a shared encoder and task solver."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import model as v13_model

D_IN = v13_model.D_IN
TRAIN_TARGET_STEPS = v13_model.TRAIN_TARGET_STEPS
accuracy = v13_model.accuracy

VALID_ARMS = ("B", "C", "D", "E")
STATE_ROWS_CDE = 40  # [Y^T(12); K(12); Q(12); B(4)]
KVB_ROWS_B = 25      # [K(12); V(12); b(1)]
KQB_ROWS_CDE = 28    # [K(12); Q(12); B(4)]


def bernoulli_kl_with_logits(teacher_logits: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """Average KL divergence from the detached late prediction to the early prediction."""
    t = teacher_logits.detach()
    p_pos = torch.sigmoid(t)
    p_neg = torch.sigmoid(-t)
    log_p_pos = F.logsigmoid(t)
    log_p_neg = F.logsigmoid(-t)
    log_q_pos = F.logsigmoid(student_logits)
    log_q_neg = F.logsigmoid(-student_logits)
    kl = p_pos * (log_p_pos - log_q_pos) + p_neg * (log_p_neg - log_q_neg)
    return kl.mean()


class V14(v13_model.LearnerModel):
    """B uses a delta update. C and E update all matrix blocks. D writes only the readout."""

    def __init__(self, mode: str = "B", d: int = 136, heads: int = 4, blocks: int = 2):
        if mode not in VALID_ARMS:
            raise ValueError(f"Unknown V14 mode: {mode}. Expected one of {VALID_ARMS}")

        super().__init__(mode="phi", d=d, heads=heads, blocks=blocks)
        del self.state_net
        self.mode = mode
        self.config = dict(mode=mode, d=d, heads=heads, blocks=blocks)

        bound = 1.0 / math.sqrt(D_IN)
        if mode == "B":

            self.kvb = nn.Parameter(torch.empty(KVB_ROWS_B, D_IN))
            nn.init.uniform_(self.kvb, -bound, bound)
        else:

            self.kqb0 = nn.Parameter(torch.empty(KQB_ROWS_CDE, D_IN))
            nn.init.uniform_(self.kqb0, -bound, bound)

    def init_state(self, b: int) -> torch.Tensor:
        """The leading block stores the transpose of Y. The other blocks are untransposed."""
        if self.mode == "B":
            return self.state0.unsqueeze(0).expand(b, D_IN, D_IN).clone()
        s0 = torch.cat([self.state0, self.kqb0], dim=0)
        return s0.unsqueeze(0).expand(b, STATE_ROWS_CDE, D_IN).clone()

    def step(
        self,
        f: torch.Tensor,
        y: torch.Tensor,
        W: torch.Tensor,
        state: torch.Tensor,
        write_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the old state first. Return the next task vector, state, and both candidate changes."""

        p = (f * W).sum(dim=-1)
        u_w = torch.cat([f, W, y.unsqueeze(-1), p.clamp(-8.0, 8.0).unsqueeze(-1)], dim=-1)
        h = self.enc_w(u_w)
        a, r = self.act_head(h), self.res_head(h)


        phi = state[:, :D_IN, :]
        hs = torch.bmm(a.unsqueeze(1), phi).squeeze(1)
        dw = 2.0 * torch.tanh(0.5 * (hs + r))
        W_next = W + dw

        if not write_state:

            return W_next, state, dw, torch.zeros_like(state)

        if self.mode == "B":
            if state.ndim != 3 or state.shape[1] != D_IN or state.shape[2] != D_IN:
                raise ValueError(f"Mode B expects state shape [n, 12, 12], got {tuple(state.shape)}")
            K = self.kvb[:D_IN]
            V = self.kvb[D_IN : 2 * D_IN]
            b_vec = self.kvb[2 * D_IN : 2 * D_IN + 1]

            k = F.softmax(F.linear(a, K), dim=-1)
            v = F.linear(a, V)
            eta = torch.sigmoid(F.linear(a, b_vec))  # [n, 1]

            Y = phi.transpose(-1, -2)
            Yk = torch.bmm(Y, k.unsqueeze(-1)).squeeze(-1)
            dY = eta.unsqueeze(-1) * (v - Yk).unsqueeze(-1) * k.unsqueeze(1)
            ds = dY.transpose(-1, -2)
            state_next = state + ds
            return W_next, state_next, dw, ds


        if state.ndim != 3 or state.shape[1] != STATE_ROWS_CDE or state.shape[2] != D_IN:
            raise ValueError(f"Mode {self.mode} expects state shape [n, 40, 12], got {tuple(state.shape)}")

        Y = phi.transpose(-1, -2)
        K = state[:, 12:24, :]
        Q = state[:, 24:36, :]
        B = state[:, 36:40, :]

        a_col = a.unsqueeze(-1)
        k = F.softmax(torch.bmm(K, a_col).squeeze(-1), dim=-1)
        q = F.softmax(torch.bmm(Q, a_col).squeeze(-1), dim=-1)
        eta = torch.sigmoid(torch.bmm(B, a_col).squeeze(-1))  # [n, 4]

        q_col = q.unsqueeze(-1)
        k_col = k.unsqueeze(-1)
        k_row = k.unsqueeze(1)


        dY = eta[:, 0].view(-1, 1, 1) * (torch.bmm(Y, q_col) - torch.bmm(Y, k_col)) * k_row
        d_phi = dY.transpose(-1, -2)

        if self.mode == "D":

            ds = torch.cat([d_phi, torch.zeros_like(state[:, D_IN:, :])], dim=1)
        else:
            dK = eta[:, 1].view(-1, 1, 1) * (torch.bmm(K, q_col) - torch.bmm(K, k_col)) * k_row
            dQ = eta[:, 2].view(-1, 1, 1) * (torch.bmm(Q, q_col) - torch.bmm(Q, k_col)) * k_row
            dB = eta[:, 3].view(-1, 1, 1) * (torch.bmm(B, q_col) - torch.bmm(B, k_col)) * k_row
            ds = torch.cat([d_phi, dK, dQ, dB], dim=1)

        state_next = state + ds
        return W_next, state_next, dw, ds

    def meta_loss(self, ep: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """The E arm adds a detached 16-to-2/4/8 teacher term to the same supervised loss."""
        if self.mode != "E":
            return super().meta_loss(ep)

        b, ns, nq = ep["xs"].shape[0], ep["xs"].shape[1], ep["xsq"].shape[1]
        x_all = torch.cat([ep["xs"], ep["xsq"], ep["xt_near"], ep["xtq_near"]], dim=1)
        fs, fsq, ft, ftq = self.encode(x_all).split([ns, nq, ns, nq], dim=1)

        W, state = self.init_W(b), self.init_state(b)
        for t in range(ns):
            W, state, _, _ = self.step(fs[:, t], ep["ys"][:, t], W, state, write_state=True)
        l_src = F.binary_cross_entropy_with_logits(self.predict(fsq, W), (ep["ysq"] > 0.0).float())

        W = self.init_W(b)
        ytq_bin, losses, accs = (ep["ytq_near"] > 0.0).float(), [l_src], {}
        target_logits: dict[int, torch.Tensor] = {}
        for t in range(ns):
            W, state, _, _ = self.step(ft[:, t], ep["yt_near"][:, t], W, state, write_state=False)
            k = t + 1
            if k in TRAIN_TARGET_STEPS:
                logits = self.predict(ftq, W)
                target_logits[k] = logits
                losses.append(F.binary_cross_entropy_with_logits(logits, ytq_bin))
                accs[f"k{k}"] = float(accuracy(logits.detach(), ep["ytq_near"]).mean())

        bce_loss = sum(losses) / len(losses)
        teacher = target_logits[16].detach()
        kl_terms = [bernoulli_kl_with_logits(teacher, target_logits[k]) for k in (2, 4, 8)]
        kl_loss = sum(kl_terms) / len(kl_terms)
        loss = bce_loss + kl_loss

        accs["loss"] = float(loss.detach())
        accs["src_loss"] = float(l_src.detach())
        accs["bce_loss"] = float(bce_loss.detach())
        accs["kl_loss"] = float(kl_loss.detach())
        return loss, accs
