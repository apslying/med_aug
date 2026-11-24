import torch
import torch.nn.functional as F


def damped_pos_weight(labels, max_weight=20.0):
    """pos_weight[c] = sqrt(n_neg / n_pos), clamped at max_weight. labels: [N, C] array (train only)."""
    labels = torch.as_tensor(labels, dtype=torch.float64)
    n_pos = labels.sum(0).clamp(min=1)
    n_neg = labels.shape[0] - n_pos
    return torch.sqrt(n_neg / n_pos).clamp(max=max_weight).float()


def multilabel_bce(logits, targets, pos_weight=None, sample_weight=None):
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets, pos_weight=pos_weight, reduction="none")
    loss = loss.mean(1)
    if sample_weight is not None:
        return (loss * sample_weight).sum() / sample_weight.sum()
    return loss.mean()
