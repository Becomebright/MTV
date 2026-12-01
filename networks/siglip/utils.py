import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed.nn as dist_nn


def all_gather_varlen(x: torch.Tensor):
    """
    All-gather variable-length tensors along dim 0 across distributed ranks.

    Returns:
        x_all: concatenated tensor of shape (sum(sizes), *x.shape[1:])
        sizes: per-rank batch sizes of shape [world_size]
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return x, torch.tensor([x.shape[0]], device=x.device)

    ws = dist.get_world_size()
    sz = torch.tensor([x.shape[0]], device=x.device)
    sizes = torch.cat(dist_nn.all_gather(sz)).to(torch.long)
    max_B = int(sizes.max().item())
    if max_B == 0:
        return x, sizes

    if x.shape[0] < max_B:
        x = F.pad(x, (0,) * (2 * (x.dim() - 1)) + (0, max_B - x.shape[0]))

    xs = dist_nn.all_gather(x)
    x_all = torch.cat([xs[r][:sizes[r]] for r in range(ws)], dim=0)
    return x_all, sizes


def siglip_loss_global(
    t_embed, v_embed,
    logit_scale, logit_bias,
    varlen: bool = False,
):
    """
    Global SigLIP sigmoid contrastive loss across all distributed ranks.

    Args:
        varlen: Set True when per-rank batch sizes may differ (e.g., CLOC bboxes).
            When False (equal per-rank batch sizes), avoids size all_gather and CPU-GPU sync.
    """
    device = t_embed.device
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1

    B_local = t_embed.shape[0]
    if varlen:
        v_all, sizes = all_gather_varlen(v_embed)
        if B_local == 0 or v_all.shape[0] == 0:
            return (t_embed.sum() + v_all.sum()) * 0.0
        prefix = int(sizes[:rank].sum().item()) if world_size > 1 else 0
    else:
        v_all = torch.cat(dist_nn.all_gather(v_embed), dim=0) if world_size > 1 else v_embed
        prefix = rank * B_local

    logits = t_embed @ v_all.t()  # (B_local, B_global)
    logits = logits * logit_scale.exp().to(device) + logit_bias.to(device)

    labels = torch.zeros_like(logits, dtype=logits.dtype, device=device)
    rows = torch.arange(B_local, device=device)
    cols = prefix + rows
    labels[rows, cols] = 1.0

    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='sum') / B_local
    return loss
