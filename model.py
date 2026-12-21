from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn



@dataclass(frozen=True)
class LineModelConfig:
    input_dim: int = 768
    hidden_dim: int = 256
    common_dim: int = 256
    specific_dim: int = 64
    dropout: float = 0.1
    logvar_min: float = -10.0
    logvar_max: float = 10.0
    attention_eps: float = 1e-8
    min_lovo_context_views: int = 2

    def validate(self):
        if (self.input_dim, self.common_dim, self.specific_dim) != (768, 256, 64):
            raise ValueError("Frozen interface requires input=768, H=256, each U=64.")
        if self.logvar_min >= self.logvar_max or self.attention_eps <= 0:
            raise ValueError("Invalid numerical configuration.")



@dataclass
class LineModelOutput:
    H: torch.Tensor
    U: torch.Tensor
    joint_features: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    q_mu: torch.Tensor
    q_logvar: torch.Tensor
    prior_mu: torch.Tensor
    prior_logvar: torch.Tensor
    lovo_predictions: torch.Tensor
    lovo_targets: torch.Tensor
    lovo_mask: torch.Tensor
    active_mask: torch.Tensor
    row_mask: torch.Tensor
    h_logits: torch.Tensor
    joint_logits: torch.Tensor


class MLP(nn.Module):
    def __init__(self, din, dout, dropout=0.1, dh=None):
        super().__init__()
        dh = dh or max(din, dout)
        self.net = nn.Sequential(
            nn.Linear(din, dh), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dh, dout)
        )

    def forward(self, x):
        return self.net(x)


class LineModel(nn.Module):
    VIEW_NAMES = ("T", "A", "C", "D")

    def __init__(self, config: Optional[LineModelConfig] = None):
        super().__init__()
        self.cfg = config or LineModelConfig()
        self.cfg.validate()

        self.view_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.LayerNorm(256))
            for _ in range(4)
        ])
        self.attn_score = nn.Sequential(
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 1, bias=False)
        )
        self.q_nets = nn.ModuleList([
            MLP(256, 128, self.cfg.dropout, 256) for _ in range(4)
        ])
        self.prior_nets = nn.ModuleList([
            MLP(256, 128, self.cfg.dropout, 256) for _ in range(4)
        ])
        self.lovo_decoders = nn.ModuleList([
            MLP(256, 256, self.cfg.dropout, 256) for _ in range(4)
        ])
        self.h_classifier = MLP(256, 2, self.cfg.dropout, 256)

        # Joint residual branch: concat four 64-D U views, then project to 256-D.
        # No bias ensures a fully masked U produces exactly zero increment.
        self.u_residual_proj = nn.Linear(256, 256, bias=False)
        self.residual_alpha = 0.1
        self.joint_classifier = MLP(256, 2, self.cfg.dropout, 512)


    def _attention(self, z, active):
        logits = self.attn_score(z).squeeze(-1)
        has_any = active.any(dim=-1, keepdim=True)
        masked = logits.masked_fill(~active, torch.finfo(logits.dtype).min)
        masked = torch.where(has_any, masked, torch.zeros_like(masked))
        weights = torch.softmax(masked, dim=-1) * active.to(logits.dtype)
        weights = weights / weights.sum(
            -1, keepdim=True
        ).clamp_min(self.cfg.attention_eps)
        return weights * has_any.to(weights.dtype)

    def _fuse(self, z, active):
        attention = self._attention(z, active)
        return (attention.unsqueeze(-1) * z).sum(dim=2), attention

    def forward(self, x, row_mask, view_mask, target_mean=None,
                target_std=None, sample_latent=None):
        if x.ndim != 4 or x.shape[2:] != (4, 768):
            raise ValueError(f"x must be [B,L,4,768], got {tuple(x.shape)}")
        if row_mask.shape != x.shape[:2] or view_mask.shape != x.shape[:3]:
            raise ValueError("row_mask [B,L] and view_mask [B,L,4] required")

        row_mask, view_mask = row_mask.bool(), view_mask.bool()
        active = row_mask.unsqueeze(-1) & view_mask
        if torch.any(row_mask & ~view_mask[..., 0]):
            raise ValueError("Text must be valid for every real source row.")

        z = torch.stack([self.view_proj[v](x[:, :, v, :]) for v in range(4)], dim=2)
        z = z * active.unsqueeze(-1).to(z.dtype)
        H, attention = self._fuse(z, active)
        H = H * row_mask.unsqueeze(-1).to(H.dtype)

        preds, targets, masks = [], [], []
        for v in range(4):
            other = active.clone()
            other[..., v] = False
            z_minus = z * other.unsqueeze(-1).to(z.dtype)
            h_minus, _ = self._fuse(z_minus, other)
            h_minus = h_minus * row_mask.unsqueeze(-1).to(h_minus.dtype)
            pred = self.lovo_decoders[v](h_minus)

            if target_mean is not None:
                mean = target_mean[v].to(z).view(1, 1, 256)
                std = target_std[v].to(z).view(1, 1, 256).clamp_min(1e-6)
                target = (z[:, :, v, :] - mean) / std
            else:
                target = z[:, :, v, :]
            target = target.detach()

            eligible = active[..., v] & (
                other.sum(-1) >= self.cfg.min_lovo_context_views
            )
            preds.append(pred * row_mask.unsqueeze(-1).to(pred.dtype))
            targets.append(target)
            masks.append(eligible & row_mask)

        lovo_predictions = torch.stack(preds, dim=2)
        lovo_targets = torch.stack(targets, dim=2)
        lovo_mask = torch.stack(masks, dim=2)

        if sample_latent is None:
            sample_latent = self.training

        qmus, qlvs, pmus, plvs, us = [], [], [], [], []
        for v in range(4):
            qm, qlv = self.q_nets[v](z[:, :, v, :]).chunk(2, dim=-1)
            pm, plv = self.prior_nets[v](H).chunk(2, dim=-1)
            qlv = qlv.clamp(self.cfg.logvar_min, self.cfg.logvar_max)
            plv = plv.clamp(self.cfg.logvar_min, self.cfg.logvar_max)
            u = (qm + torch.exp(0.5 * qlv) * torch.randn_like(qm)
                 if sample_latent else qm)

            valid = active[..., v].unsqueeze(-1)
            qm = qm * valid.to(qm.dtype)
            qlv = qlv * valid.to(qlv.dtype)
            u = u * valid.to(u.dtype)
            pm = pm * row_mask.unsqueeze(-1).to(pm.dtype)
            plv = plv * row_mask.unsqueeze(-1).to(plv.dtype)
            qmus.append(qm)
            qlvs.append(qlv)
            pmus.append(pm)
            plvs.append(plv)
            us.append(u)

        q_mu, q_logvar = torch.stack(qmus, 2), torch.stack(qlvs, 2)
        prior_mu, prior_logvar = torch.stack(pmus, 2), torch.stack(plvs, 2)
        U = torch.stack(us, 2)

        delta_u = self.u_residual_proj(U.flatten(start_dim=2))
        delta_u = delta_u * row_mask.unsqueeze(-1).to(delta_u.dtype)
        joint_features = H + self.residual_alpha * delta_u
        joint_features = joint_features * row_mask.unsqueeze(-1).to(joint_features.dtype)

        h_logits = self.h_classifier(H) * row_mask.unsqueeze(-1).to(H.dtype)
        joint_logits = (
            self.joint_classifier(joint_features)
            * row_mask.unsqueeze(-1).to(joint_features.dtype)
        )

        return LineModelOutput(
            H=H, U=U, joint_features=joint_features,
            attention=attention, projected=z,
            q_mu=q_mu, q_logvar=q_logvar,
            prior_mu=prior_mu, prior_logvar=prior_logvar,
            lovo_predictions=lovo_predictions, lovo_targets=lovo_targets,
            lovo_mask=lovo_mask, active_mask=active, row_mask=row_mask,
            h_logits=h_logits, joint_logits=joint_logits,
        )


class TextFileHead(nn.Module):
    """Frozen 768-D CodeT5 row vectors -> hierarchical BiGRU + attention -> file logit."""

    def __init__(self, row_chunk=512, dropout=0.2):
        super().__init__()
        self.row_chunk = row_chunk
        self.proj = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU())
        self.local_gru = nn.GRU(256, 128, batch_first=True, bidirectional=True)
        self.local_attn = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))
        self.global_gru = nn.GRU(256, 128, batch_first=True, bidirectional=True)
        self.global_attn = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward_file(self, text_rows):
        z = self.proj(text_rows)
        chunks = []
        for st in range(0, len(z), self.row_chunk):
            h, _ = self.local_gru(z[st:st + self.row_chunk].unsqueeze(0))
            h = h.squeeze(0)
            a = torch.softmax(self.local_attn(h).squeeze(-1), dim=0)
            chunks.append((a[:, None] * h).sum(0))
        c = torch.stack(chunks)
        g, _ = self.global_gru(c.unsqueeze(0))
        g = g.squeeze(0)
        a = torch.softmax(self.global_attn(g).squeeze(-1), dim=0)
        return self.head((a[:, None] * g).sum(0)).squeeze(-1)
