# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import torch
from torch.nn import functional as F


class FeaturePyramid:
    @staticmethod
    def _select_feature_batch(feature: torch.Tensor, batch_size: int) -> torch.Tensor:
        if feature.shape[0] == batch_size:
            return feature
        if feature.shape[0] == 1:
            return feature.expand(batch_size, -1, -1, -1)
        if feature.shape[0] > batch_size:
            return feature[:batch_size]
        raise ValueError(
            f"Cannot select batch {batch_size} from FPN feature batch {feature.shape[0]}."
        )

    def _selected_geco3_fpn(
        self, out: dict | None, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if out is None:
            raise RuntimeError("GECO3 FPN decoding requires decoder context.")
        backbone_out = out.get("prev_encoder_out", {}).get("backbone_out", {})
        features = backbone_out.get("backbone_fpn", [])
        if len(features) < 2:
            raise RuntimeError("GECO3 requires SAM3 X1 and X2 backbone FPN features.")
        x1 = self._select_feature_batch(features[0], batch_size)
        x2 = self._select_feature_batch(features[1], batch_size)
        return x1, x2

    def _reshape_encoder_memory_to_grid(
        self, memory: torch.Tensor, encoder_out: dict
    ) -> torch.Tensor:
        spatial_shapes = encoder_out["spatial_shapes"]
        if spatial_shapes.shape[0] != 1:
            raise NotImplementedError(
                "GECO3 currently supports one encoder feature level."
            )
        batch_size = memory.shape[1]
        sequence_length = memory.shape[0]
        height = int(spatial_shapes[0, 0])
        width = int(spatial_shapes[0, 1])
        if height * width != sequence_length:
            raise ValueError(
                f"Encoder memory has {sequence_length} tokens but spatial shape "
                f"is {height}x{width}."
            )
        return memory.permute(1, 2, 0).reshape(
            batch_size,
            self.hidden_dim,
            height,
            width,  # type: ignore[attr-defined]
        )

    def _blend_pyramid_features(
        self, first: torch.Tensor, second: torch.Tensor, index: int
    ) -> torch.Tensor:
        weights = F.softplus(self.geco3_fpn_merge_logits[index])
        weights = weights / (weights.sum() + 1e-4)
        weights = weights.to(dtype=first.dtype)
        return weights[0] * first + weights[1] * second

    def _apply_geco3_prompt_attention(
        self,
        fmap: torch.Tensor,
        prompt: torch.Tensor,
        prompt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not bool(getattr(self, "geco3_fpn_prompt_cross_attn_enabled", True)):
            return fmap
        batch_size, channels, height, width = fmap.shape
        query = fmap.flatten(2).permute(2, 0, 1)

        key_padding_mask = prompt_mask
        all_masked = None
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(
                device=query.device, dtype=torch.bool
            )
            all_masked = key_padding_mask.all(dim=1)
            if all_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked] = False

        context, _ = self.geco3_fpn_prompt_cross_attn(
            query=self.geco3_fpn_prompt_query_norm(query),
            key=self.geco3_fpn_prompt_key_norm(prompt),
            value=prompt,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        if all_masked is not None and all_masked.any():
            context = context.masked_fill(all_masked[None, :, None], 0.0)
        context = context.permute(1, 2, 0).reshape(batch_size, channels, height, width)
        prompt_scale = self.geco3_fpn_prompt_scale.to(dtype=context.dtype).view(
            1, -1, 1, 1
        )
        return fmap + context * prompt_scale

    def _make_geco3_fpn(
        self,
        memory: torch.Tensor,
        encoder_out: dict,
        out: dict,
        prompt: torch.Tensor,
        prompt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        encoder_feature = self._reshape_encoder_memory_to_grid(memory, encoder_out)
        x1, x2 = self._selected_geco3_fpn(out, encoder_feature.shape[0])
        x1 = x1.to(device=encoder_feature.device, dtype=encoder_feature.dtype)
        x2 = x2.to(device=encoder_feature.device, dtype=encoder_feature.dtype)

        c_up = F.interpolate(
            encoder_feature,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self._blend_pyramid_features(c_up, x2, 0)
        fused = F.relu(
            self.geco3_fpn_merge_norms[0](self.geco3_fpn_merge_convs[0](fused)),
            inplace=False,
        )

        x1_down = F.interpolate(
            x1,
            size=fused.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self._blend_pyramid_features(fused, x1_down, 1)
        fused = F.relu(
            self.geco3_fpn_merge_norms[1](self.geco3_fpn_merge_convs[1](fused)),
            inplace=False,
        )

        fused = self._apply_geco3_prompt_attention(fused, prompt, prompt_mask)
        return self.geco3_fpn_refinement(fused)
