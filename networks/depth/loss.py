import torch
import torch.nn as nn


def robust_normalize(x):
    x_flat = x.view(x.shape[0], -1)
    t = torch.median(x_flat, dim=1).values

    x_shift = x - t.view(-1, 1, 1)

    s = torch.mean(x_shift.abs(), (1, 2))
    s = torch.clamp(s, min=1e-6)
    
    return x_shift / s.view(-1, 1, 1)


def gradient_loss(prediction, target):
    diff = prediction - target
    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    image_loss = torch.mean(grad_x) + torch.mean(grad_y)

    return image_loss


class GradientLoss(nn.Module):
    def __init__(self, scales=4):
        super().__init__()
        self.__scales = scales

    def forward(self, prediction, target):
        total = 0
        for scale in range(self.__scales):
            step = pow(2, scale)
            total += gradient_loss(prediction[:, ::step, ::step], target[:, ::step, ::step])

        return total


def ssi_trim_loss(residual):
    b, h, w = residual.shape
    m = h * w
    u_m = int(0.9 * m)
    abs_residual = torch.abs(residual)
    flat_abs_residual = abs_residual.view(b, -1)
    # Sort the absolute residuals of each sample in ascending order
    _, sorted_idx = torch.sort(flat_abs_residual.detach(), dim=1)
    # Keep the 90% smallest residuals (trim the largest 10%)
    kept_idx = sorted_idx[:, :u_m]
    kept_abs_residual = torch.gather(flat_abs_residual, 1, kept_idx)
    # Sum the kept residuals
    sum_kept_abs_residual = torch.sum(kept_abs_residual, dim=1)
    # Normalize by twice the number of pixels
    loss_per_batch = sum_kept_abs_residual / (2 * m)
    # Average over the batch
    loss = torch.mean(loss_per_batch)
    return loss


class ScaleAndShiftInvariantLoss(nn.Module):
    def __init__(self, alpha=2, scales=4):
        super().__init__()

        self.__data_loss = ssi_trim_loss
        self.__regularization_loss = GradientLoss(scales=scales)
        self.__alpha = alpha

    def forward(self, prediction, target):
        prediction_ssi = robust_normalize(prediction)
        target_ssi = robust_normalize(target)

        total = self.__data_loss(prediction_ssi - target_ssi)
        if self.__alpha > 0:
            total += self.__alpha * self.__regularization_loss(prediction_ssi, target_ssi)

        return total
