"""Synchronous time grids for the evaluated video and action streams."""

import torch


def schedule_sync(shift_video, shift_action):
    def grid(shift):
        sigmas = torch.linspace(1.0, 0.0, 11)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        return (sigmas * 1000).tolist()

    return list(zip(grid(shift_video), grid(shift_action))) + [(0.0, 0.0)]


def velocity(prediction, noisy, sigma):
    denominator = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32).clamp_min(0.05)
    return ((noisy.float() - prediction.float()) / denominator).to(prediction.dtype)
