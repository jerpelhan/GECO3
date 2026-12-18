# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""GECO3 direct bounding-box regression and instance masks."""

from pathlib import Path

import torch
from torch import nn

from .backbone import (
    build_vision,
    _create_text_encoder,
    _create_vl_backbone,
    _create_transformer_encoder,
    _create_geometry_encoder,
)
from .features import FeaturePyramid
from .geometry_encoders import Prompt
from .layers import (
    Geco3DensePredictionHead,
    Geco3LargeKernelGRNBlock,
    Geco3BoxRefinementBlock,
    _decode_dense_tlrb,
)
from .model_misc import MLP, MultiheadAttentionWrapper
from .pixels import PixelDecoder


class MaskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attend_prompt = MultiheadAttentionWrapper(
            num_heads=8,
            dropout=0,
            embed_dim=256,
        )
        self.cross_attn_norm = nn.LayerNorm(256)
        self.pixel_decoder = PixelDecoder(256, 2)
        self.instance_seg_head = nn.Conv2d(256, 256, 1)

    def forward(self, memory, features, prompt, prompt_mask):
        conditioned = (
            memory
            + self.cross_attend_prompt(
                query=self.cross_attn_norm(memory),
                key=prompt,
                value=prompt,
                key_padding_mask=prompt_mask,
            )[0]
        )
        features = list(features)
        features[-1] = conditioned.permute(1, 2, 0).reshape_as(features[-1])
        return self.instance_seg_head(self.pixel_decoder(features))


class GECO3(FeaturePyramid, nn.Module):
    def __init__(self, refinement_width=0):
        super().__init__()
        vocabulary = (
            Path(__file__).resolve().parents[1] / "assets/bpe_simple_vocab_16e6.txt.gz"
        )
        self.backbone = _create_vl_backbone(
            build_vision(), _create_text_encoder(str(vocabulary))
        )
        self.geometry_encoder = _create_geometry_encoder()
        self.transformer = nn.Module()
        self.transformer.encoder = _create_transformer_encoder()
        self.segmentation_head = MaskHead()
        self.hidden_dim = 256

        self.geco3_fpn_merge_logits = nn.ParameterList(
            [nn.Parameter(torch.zeros(2)) for _ in range(2)]
        )
        self.geco3_fpn_merge_convs = nn.ModuleList(
            [nn.Conv2d(256, 256, 3, padding=1) for _ in range(2)]
        )
        self.geco3_fpn_merge_norms = nn.ModuleList(
            [nn.GroupNorm(8, 256) for _ in range(2)]
        )
        self.geco3_fpn_prompt_query_norm = nn.LayerNorm(256)
        self.geco3_fpn_prompt_key_norm = nn.LayerNorm(256)
        self.geco3_fpn_prompt_cross_attn = nn.MultiheadAttention(256, 8, dropout=0.1)
        self.geco3_fpn_prompt_scale = nn.Parameter(torch.full((256,), 1e-3))
        self.geco3_fpn_refinement = nn.Sequential(
            Geco3LargeKernelGRNBlock(),
            Geco3LargeKernelGRNBlock(),
        )
        self.geco3_objectness_head = Geco3DensePredictionHead(256, 1)
        self.geco3_tlrb_head = Geco3DensePredictionHead(256, 4)
        self.geco3_box_refinement = (
            nn.Sequential(
                *[Geco3BoxRefinementBlock(256, refinement_width) for _ in range(2)]
            )
            if refinement_width
            else nn.Identity()
        )
        self.geco3_mask_query_mlp = MLP(256, 256, 256, num_layers=3)

    def forward(self, image, text, boxes):
        """One image [1,3,1008,1008], text, and normalized CXCYWH exemplars [N,4]."""
        backbone = self.backbone.forward_image(image)
        language = self.backbone.forward_text(
            [text or "visual"], device=str(image.device)
        )
        features = backbone["backbone_fpn"]
        image_features = [features[-1].flatten(2).permute(2, 0, 1)]
        positions = [backbone["vision_pos_enc"][-1].flatten(2).permute(2, 0, 1)]
        sizes = [features[-1].shape[-2:]]
        geometry = Prompt(
            box_embeddings=boxes.reshape(-1, 1, 4),
            box_mask=torch.zeros(1, len(boxes), dtype=torch.bool, device=image.device),
            box_labels=torch.ones(len(boxes), 1, dtype=torch.bool, device=image.device),
        )
        geo_features, geo_mask = self.geometry_encoder(
            geo_prompt=geometry,
            img_feats=image_features,
            img_sizes=sizes,
            img_pos_embeds=positions,
        )
        prompt = torch.cat([language["language_features"], geo_features], dim=0)
        prompt_mask = torch.cat([language["language_mask"], geo_mask], dim=1)
        encoded = self.transformer.encoder(
            src=image_features,
            src_key_padding_mask=None,
            src_pos=positions,
            prompt=prompt,
            prompt_pos=torch.zeros_like(prompt),
            prompt_key_padding_mask=prompt_mask,
            feat_sizes=sizes,
        )
        context = {"prev_encoder_out": {"backbone_out": backbone}}
        fmap = self._make_geco3_fpn(
            encoded["memory"], encoded, context, prompt, prompt_mask
        )
        scores = self.geco3_objectness_head(fmap)
        distances = (
            self.geco3_tlrb_head(self.geco3_box_refinement(fmap)).sigmoid() - 1 / 144
        )
        predicted_boxes, _, _ = _decode_dense_tlrb(scores, distances, clip_boxes=True)
        return {
            "boxes": predicted_boxes[0],
            "scores": scores.sigmoid().flatten(),
            "queries": fmap.flatten(2).transpose(1, 2)[0],
            "memory": encoded["memory"],
            "features": features,
            "prompt": prompt,
            "prompt_mask": prompt_mask,
        }

    def mask_pixels(self, output):
        return self.segmentation_head(
            output["memory"],
            output["features"],
            output["prompt"],
            output["prompt_mask"],
        )[0]

    def mask_logits(self, output, pixels, query_ids):
        embeddings = self.geco3_mask_query_mlp(output["queries"][query_ids])
        return torch.einsum("nc,chw->nhw", embeddings, pixels)


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    adapter = state.get("geco3_box_refinement.0.conv1.weight")
    # Meta construction avoids allocating a second copy of the large backbone.
    with torch.device("meta"):
        model = GECO3(refinement_width=adapter.shape[0] if adapter is not None else 0)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to(device)
