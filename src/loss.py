import torch
import torch.nn.functional as F


def mask_visited_logits(
    logits: torch.Tensor,
    visited_mask: torch.Tensor,
) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] != 100:
        raise ValueError("logits must have shape (B, 100).")
    if logits.dtype != torch.float32:
        raise ValueError("logits must have dtype torch.float32.")

    if visited_mask.shape != logits.shape:
        raise ValueError("visited_mask must have the same shape as logits.")
    if visited_mask.dtype != torch.bool:
        raise ValueError("visited_mask must have dtype torch.bool.")

    if visited_mask.all(dim=1).any():
        raise ValueError("Each sample must have at least one unvisited city.")

    return logits.masked_fill(visited_mask, float("-inf"))


def calculate_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    visited_mask: torch.Tensor,
) -> torch.Tensor:
    masked_logits = mask_visited_logits(logits, visited_mask)
    batch_size = logits.shape[0]

    if batch_size == 0:
        raise ValueError("The batch must contain at least one sample.")
    if targets.shape != (batch_size,):
        raise ValueError("targets must have shape (B,).")
    if targets.dtype != torch.long:
        raise ValueError("targets must have dtype torch.long.")
    if ((targets < 0) | (targets >= logits.shape[1])).any():
        raise ValueError("Target city indices must be between 0 and 99.")

    if visited_mask.gather(1, targets.unsqueeze(1)).any():
        raise ValueError("Each target must be an unvisited city.")

    return F.cross_entropy(masked_logits, targets, reduction="mean")