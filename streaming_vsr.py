"""Display-side operators for decoded RGB and a native SR prediction."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


CURRENT = 28
COLOR_CAP = 0.035
DETAIL_CAP = 0.018
WEIGHTS = Path(__file__).resolve().parent / "weights" / "heads.pt"


def _box(image, width):
    return F.avg_pool2d(image, width, stride=1, padding=width // 2, count_include_pad=False)


def _luma(rgb):
    return rgb[:, :1] * 0.299 + rgb[:, 1:2] * 0.587 + rgb[:, 2:] * 0.114


def _up4(image):
    return F.interpolate(image, scale_factor=4, mode="bilinear", align_corners=False)


def current_features(decoded, native, qp=28):
    """Compute the 28 frozen-head features for an NCHW pair and a shared scalar QP."""
    if (decoded.ndim != 4 or native.ndim != 4 or decoded.shape[1] != 3
            or decoded.shape[:2] != native.shape[:2]
            or native.shape[-2:] != tuple(4 * size for size in decoded.shape[-2:])):
        raise ValueError("Expected matching NCHW RGB tensors and a native 4x prediction")
    bounded = native.clamp(0, 1)
    observed = F.interpolate(bounded, scale_factor=0.25, mode="bicubic",
                             align_corners=False, antialias=True)
    delta = decoded - observed
    coarse = _box(delta, 3)
    broad = _box(delta, 9)
    light = _luma(decoded)
    texture = _box((light - _box(light, 3)).abs(), 3)
    dx = torch.roll(light, 1, -1) - torch.roll(light, -1, -1)
    dy = torch.roll(light, 1, -2) - torch.roll(light, -1, -2)
    dx[..., [0, -1]] = 0
    dy[..., [0, -1], :] = 0
    detail = F.avg_pool2d((bounded - _up4(observed)).abs(), 4)
    quality = torch.full_like(light, (qp - 28.0) / 12.0)
    features = torch.cat((
        2 * (decoded - 0.5), 2 * (_box(decoded, 9) - 0.5),
        16 * delta, 16 * coarse, 16 * broad, 16 * detail,
        8 * texture, 4 * dx, 4 * dy, quality,
        16 * _box(delta.abs(), 5), 4 * (light - _box(light, 9)),
        16 * _box(detail.mean(1, keepdim=True), 5),
        16 * (_luma(observed) - light).abs(),
    ), dim=1)
    return features.clamp(-4, 4)


class DisplayResidual(nn.Module):
    """Render a bounded current-frame correction on an existing 4x prediction."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(CURRENT, 32, 1), nn.SiLU(),
            nn.Conv2d(32, 24, 1), nn.SiLU(),
        )
        self.color = nn.Conv2d(24, 3, 1)
        self.spatial = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1, groups=24), nn.SiLU(),
            nn.Conv2d(24, 16, 1),
        )

    @classmethod
    def pretrained(cls, path=WEIGHTS):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict(checkpoint["weights"]["frequency_rgb"])
        return model.eval()

    def forward(self, decoded, native, qp=28, *, color=True, detail=True):
        features = current_features(decoded, native, qp)
        code = self.trunk(features.contiguous(memory_format=torch.channels_last))
        prediction = native
        if color:
            prediction = prediction + _up4(COLOR_CAP * self.color(code).tanh())
        if detail:
            coefficients = self.spatial(code).tanh()
            centered = coefficients - coefficients.mean(1, keepdim=True)
            prediction = prediction + F.pixel_shuffle(0.5 * DETAIL_CAP * centered, 4)
        return prediction.clamp(0, 1)


def back_project(native, decoded, qp=None, *, mode="fixed"):
    """Apply one bounded observation correction with fixed, adaptive or zero tolerance."""
    if mode == "zero":
        noise = 0.0
    elif mode in ("fixed", "adaptive"):
        q = 28 if mode == "fixed" or qp is None else qp
        noise = min(7.0, max(1.25, 1.7 * 2 ** ((q - 24) / 6))) / 255
    else:
        raise ValueError("mode must be fixed, adaptive or zero")
    resized = F.interpolate(native, size=decoded.shape[-2:], mode="bicubic",
                            align_corners=False, antialias=True)
    error = decoded - resized
    residual = error.clamp(-0.06, 0.06) if mode == "zero" else (
        (error.abs() - noise).clamp(0, 0.06) * error.sign()
    )
    lifted = F.interpolate(residual, size=native.shape[-2:], mode="bicubic", align_corners=False)
    return (native + 0.75 * lifted).clamp(0, 1)

