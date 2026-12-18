# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import torch
from torch import nn
from .model_misc import LayerNorm2d


def _resolve_group_norm_groups(channels: int, preferred_groups: int) -> int:
    groups = min(preferred_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


def _decode_dense_tlrb(
    objectness_logits_map: torch.Tensor,
    tlrb: torch.Tensor,
    *,
    clip_boxes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one TLRB candidate per dense-grid cell.

    The default is intentionally *unclipped*: training matching and regression
    must see the box actually predicted by the network.  Inference callers may
    request a clipped copy while retaining the raw result separately.
    """

    batch_size, score_channels, height, width = objectness_logits_map.shape
    if score_channels != 1:
        raise ValueError(f"Expected one objectness channel, got {score_channels}.")
    if tlrb.shape != (batch_size, 4, height, width):
        raise ValueError(
            "TLRB shape must be [B,4,H,W] aligned with objectness, got "
            f"{tuple(tlrb.shape)} and {tuple(objectness_logits_map.shape)}."
        )

    row_idx = torch.arange(height, device=tlrb.device, dtype=tlrb.dtype)
    col_idx = torch.arange(width, device=tlrb.device, dtype=tlrb.dtype)
    grid_y, grid_x = torch.meshgrid(row_idx, col_idx, indexing="ij")
    center_x = (grid_x.reshape(-1) + 0.5) / float(width)
    center_y = (grid_y.reshape(-1) + 0.5) / float(height)

    distances = tlrb.permute(0, 2, 3, 1).reshape(batch_size, height * width, 4)
    left, top, right, bottom = distances.unbind(dim=-1)
    boxes = torch.stack(
        (
            center_x.unsqueeze(0) - left,
            center_y.unsqueeze(0) - top,
            center_x.unsqueeze(0) + right,
            center_y.unsqueeze(0) + bottom,
        ),
        dim=-1,
    )
    if clip_boxes:
        boxes = boxes.clamp(0.0, 1.0)

    reference_points = torch.stack(
        (grid_y.reshape(-1).long(), grid_x.reshape(-1).long()), dim=0
    )
    objectness_logits = objectness_logits_map.flatten(2).transpose(1, 2)
    return boxes, reference_points, objectness_logits


class Geco3DensePredictionHead(nn.Module):
    """Two-layer ReLU convolutional head for a dense output map."""

    def __init__(self, in_channels: int, out_channels: int, feature_size: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU(inplace=False)
        self.output = nn.Conv2d(feature_size, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        return self.output(x)


class Geco3GlobalResponseNorm2d(nn.Module):
    """ConvNeXt-V2 global response normalization in NCHW layout."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reductions stay in FP32 under mixed precision; the normalized response
        # is cast back before the inexpensive elementwise modulation.
        spatial_norm = torch.linalg.vector_norm(
            x.float(), ord=2, dim=(-2, -1), keepdim=True
        )
        normalized = spatial_norm / (spatial_norm.mean(dim=1, keepdim=True) + self.eps)
        normalized = normalized.to(dtype=x.dtype)
        weight = self.weight.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype)
        return x + weight * (x * normalized) + bias


class Geco3LargeKernelGRNBlock(nn.Module):
    """Large-kernel ConvNeXt-V2-style residual refinement block."""

    def __init__(
        self,
        channels: int = 256,
        expansion_channels: int = 512,
        layer_scale_init: float = 1e-3,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels,
        )
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, expansion_channels, kernel_size=1)
        self.act = nn.GELU()
        self.grn = Geco3GlobalResponseNorm2d(expansion_channels)
        self.project = nn.Conv2d(expansion_channels, channels, kernel_size=1)
        self.layer_scale = nn.Parameter(
            torch.full((1, channels, 1, 1), float(layer_scale_init))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.project(x)
        return residual + self.layer_scale.to(dtype=x.dtype) * x


class Geco3BoxRefinementBlock(nn.Module):
    """Narrow spatial residual block reserved for TLRB localization.

    The final normalization starts at zero, making the entire block exactly an
    identity when warm-starting a previously trained dense box head. There is
    intentionally no activation after the residual addition.
    """

    def __init__(self, channels: int = 256, width: int = 128):
        super().__init__()
        if int(channels) <= 0 or int(width) <= 0:
            raise ValueError("Box refinement channels and width must be positive")
        self.conv1 = nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_resolve_group_norm_groups(width, 8), width)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(width, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_resolve_group_norm_groups(channels, 8), channels)
        nn.init.zeros_(self.norm2.weight)
        nn.init.zeros_(self.norm2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.act(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return x + residual
