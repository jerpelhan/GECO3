"""Run the GeCo3 Space predictor on a single image."""

import argparse

import torch
from PIL import Image, ImageOps

from geco import load_model
from inference import draw_annotations, predict, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--text", default="")
    parser.add_argument("--box", type=float, nargs=4, action="append", default=[])
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--masks", action="store_true")
    parser.add_argument("--weights", default="geco3.pt")
    parser.add_argument("--output", default="result.png")
    args = parser.parse_args()
    if not args.text.strip() and not args.box:
        parser.error("Provide --text or --box X1 Y1 X2 Y2.")

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name() if device == "cuda" else "CPU")
    model = load_model(args.weights, device)
    result = predict(model, image, args.text, args.box)
    annotations, _ = render(result, args.threshold, args.masks, show_scores=False)
    print("Count:", len(annotations["boxes"]))
    draw_annotations(annotations).save(args.output)


if __name__ == "__main__":
    main()
