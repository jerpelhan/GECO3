"""Single-image prediction. All returned objects live on CPU."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.ops import box_convert, nms
from torchvision.transforms import v2

PREPROCESS = v2.Compose(
    [
        v2.ToDtype(torch.uint8, scale=True),
        v2.Resize((1008, 1008)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5] * 3, [0.5] * 3),
    ]
)
MAX_MASKS = 100


def iter_source_masks(logits, ids, width, height):
    chunk_size = max(1, min(8, 8 * 1024 * 1024 // (width * height)))
    for start in range(0, len(ids), chunk_size):
        chunk = logits[start : start + chunk_size]
        # Resize continuous logits FIRST. The only threshold is at source resolution.
        full_size = F.interpolate(
            chunk[:, None],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        for query_id, raster in zip(
            ids[start : start + chunk_size], (full_size > 0).numpy()
        ):
            mask = Image.fromarray(raster)
            bounds = mask.getbbox()
            if bounds:
                yield query_id, bounds, mask.crop(bounds)


def source_masks(logits, ids, width, height):
    return {i: (bounds, crop) for i, bounds, crop in iter_source_masks(logits, ids, width, height)}


@torch.inference_mode()
def predict(model, image, text="", exemplars=()):
    image = image.convert("RGB")
    width, height = image.size
    device = next(model.parameters()).device
    boxes = torch.as_tensor(exemplars, dtype=torch.float32, device=device).reshape(
        -1, 4
    )
    scale = boxes.new_tensor([width, height, width, height])
    boxes = box_convert((boxes / scale).clamp(0, 1), "xyxy", "cxcywh")
    boxes[:, 2:] = boxes[:, 2:].clamp(min=1e-4)
    tensor = PREPROCESS(v2.functional.to_image(image)).unsqueeze(0).to(device)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output = model(tensor, text.strip(), boxes)
    torch.backends.cuda.matmul.allow_tf32 = False
    boxes, scores = output["boxes"].float(), output["scores"].float()
    valid = (
        torch.isfinite(boxes).all(1)
        & torch.isfinite(scores)
        & (boxes[:, 2:] > boxes[:, :2]).all(1)
        & (scores > 0.01)
    )
    ids = torch.where(valid)[0].cpu()
    boxes, scores = boxes[valid].cpu(), scores[valid].cpu()
    kept = nms(boxes, scores, 0.5)
    boxes, scores, ids = boxes[kept], scores[kept], ids[kept]
    boxes *= torch.tensor([width, height, width, height])
    # Keep continuous logits so display controls never need another GPU request.
    mask_logits = torch.empty(0, 0, 0)
    if len(ids):
        torch.backends.cuda.matmul.allow_tf32 = True
        pixels = model.mask_pixels(output)
        torch.backends.cuda.matmul.allow_tf32 = False
        mask_logits = torch.cat(
            [
                model.mask_logits(output, pixels, chunk).float().cpu()
                for chunk in ids[:MAX_MASKS].to(device).split(8)
            ]
        )
    return {
        "image": image,
        "boxes": boxes.numpy(),
        "scores": scores.numpy(),
        "ids": ids.numpy(),
        "mask_logits": mask_logits.numpy(),
    }


def render(result, threshold, show_masks, show_scores):
    if result is None:
        return None, "Total count: —"
    selected = np.flatnonzero(result["scores"] >= threshold)
    image = result["image"].copy()
    if show_masks and 0 < len(selected) <= MAX_MASKS:
        # Paint back to front and release each mask instead of retaining 100 full-size crops.
        order = selected[::-1]
        for query_id, bounds, mask in iter_source_masks(
            torch.from_numpy(result["mask_logits"][order]),
            result["ids"][order],
            *image.size,
        ):
            color = instance_color(query_id)
            crop = Image.blend(
                image.crop(bounds), Image.new("RGB", mask.size, color), 0.44
            )
            image.paste(crop, bounds, mask)
    annotations = []
    labels = []
    scale = min(1, 620 / image.width, 390 / image.height)
    for i in selected:
        x1, y1, x2, y2 = result["boxes"][i].tolist()
        label = ""
        label_box = (x1 + 2 / scale, y1 + 2 / scale, x1 + 24 / scale, y1 + 13 / scale)
        if show_scores and not any(
            label_box[0] < other[2]
            and label_box[2] > other[0]
            and label_box[1] < other[3]
            and label_box[3] > other[1]
            for other in labels
        ):
            label = f"{result['scores'][i]:.0%}"
            labels.append(label_box)
        annotations.append(
            dict(
                xmin=x1,
                ymin=y1,
                xmax=x2,
                ymax=y2,
                color=(255, 138, 24),
                label=label,
            )
        )
    return {
        "image": np.asarray(image),
        "boxes": annotations,
    }, f"Total count: **{len(selected)}**"


def draw_annotations(value):
    """Render compact scores inside boxes, rather than the annotator's large labels."""
    from PIL import ImageDraw, ImageFont

    image = Image.fromarray(value["image"]).convert("RGB")
    draw = ImageDraw.Draw(image)
    ratio = max(1, image.width / 620, image.height / 390)
    font = ImageFont.load_default(size=round(9 * ratio))
    line = max(1, round(1.2 * ratio))
    padding = max(1, round(ratio))
    for box in value["boxes"]:
        x1, y1, x2, y2 = (box[k] for k in ("xmin", "ymin", "xmax", "ymax"))
        draw.rectangle((x1, y1, x2, y2), outline=(255, 138, 24), width=line)
        if not box["label"]:
            continue
        bounds = draw.textbbox((0, 0), box["label"], font=font)
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if width + 4 * padding > x2 - x1 or height + 4 * padding > y2 - y1:
            continue
        x, y = x1 + line, y1 + line
        draw.rectangle((x, y, x + width + 2 * padding, y + height + 2 * padding), fill=(24, 28, 26))
        draw.text((x + padding - bounds[0], y + padding - bounds[1]),
                  box["label"], font=font, fill=(255, 255, 255))
    return image


def instance_color(query_id):
    stops = np.array(
        [[48, 18, 59], [38, 188, 225], [164, 252, 60], [251, 126, 33], [122, 4, 3]]
    )
    position = ((query_id * 0.61803398875) % 1) * 4
    index = min(int(position), 3)
    rgb = stops[index] + (stops[index + 1] - stops[index]) * (position - index)
    return tuple(np.rint(150 + (rgb - 150) * 0.85).astype(int))
