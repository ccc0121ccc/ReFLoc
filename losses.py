from dataclasses import dataclass
import torch
import torch.nn.functional as F

@dataclass
class LossWeights:
    lovo: float = 0.1
    cib: float = 0.01
    h: float = 1.0

def diagonal_gaussian_kl(q_mu, q_logvar, p_mu, p_logvar):
    qlv = q_logvar.float().clamp(-10, 10)
    plv = p_logvar.float().clamp(-10, 10)
    qvar, pvar = (qlv.exp(), plv.exp())
    return 0.5 * (plv - qlv + (qvar + (q_mu.float() - p_mu.float()).square()) / pvar - 1).sum(-1)

def _masked_average(values, mask):
    w = mask.to(values.dtype)
    while w.ndim < values.ndim:
        w = w.unsqueeze(-1)
    w = w.expand_as(values)
    return (values * w).sum() / w.sum().clamp_min(1.0)

def compute_losses(output, labels, row_mask, train_pos_weight, weights=None):
    weights = weights or LossWeights()
    labels, row_mask = (labels.long(), row_mask.bool())
    if labels.shape != row_mask.shape:
        raise ValueError('labels and row_mask must be [B,L]')
    real = labels[row_mask]
    if real.numel() and (not torch.all((real == 0) | (real == 1))):
        raise ValueError('Real labels must be binary.')
    pw = torch.as_tensor(train_pos_weight, device=labels.device, dtype=torch.float32)
    if not torch.isfinite(pw) or pw < 1:
        raise ValueError('train_pos_weight must be finite and >=1; calculate once on train fold.')
    class_weights = torch.stack([pw.new_tensor(1.0), pw])

    def cls(logits, mask):
        per = F.cross_entropy(logits.float().reshape(-1, 2), labels.clamp(0, 1).reshape(-1), weight=class_weights, reduction='none').view_as(labels)
        return _masked_average(per, mask)
    h_loss = cls(output.h_logits, row_mask)
    joint_loss = cls(output.joint_logits, row_mask)
    lovo_per = (output.lovo_predictions.float() - output.lovo_targets.float()).square().mean(-1)
    lovo_mask = output.lovo_mask & row_mask.unsqueeze(-1)
    lovo_loss = (lovo_per * lovo_mask.float()).sum() / lovo_mask.float().sum().clamp_min(1)
    kl = diagonal_gaussian_kl(output.q_mu, output.q_logvar, output.prior_mu, output.prior_logvar)
    cib_mask = output.active_mask & row_mask.unsqueeze(-1)
    cib_loss = (kl * cib_mask.float()).sum() / cib_mask.float().sum().clamp_min(1)
    return weights.h * h_loss + joint_loss + weights.lovo * lovo_loss + weights.cib * cib_loss
