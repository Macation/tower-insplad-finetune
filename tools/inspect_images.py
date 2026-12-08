"""Inspect local JPEG/PNG images with the unchanged InsPLAD models."""

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection_vision import VisibleModels


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models-insplad-desktop.json")
    parser.add_argument("--out", type=Path, default=Path("review-output"))
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--roi", help="Original image crop x0,y0,x1,y1; detect within it, draw on full image")
    region.add_argument("--tiles", action="store_true", help="Combine full image with nine overlapping tiles for small targets")
    args = parser.parse_args()
    roi = None
    if args.roi:
        try:
            roi = tuple(int(value) for value in args.roi.split(","))
        except ValueError:
            parser.error("--roi must be four integers: x0,y0,x1,y1")
        if len(roi) != 4 or min(roi[:2]) < 0 or roi[2] <= roi[0] or roi[3] <= roi[1]:
            parser.error("--roi must be x0,y0,x1,y1 with positive width and height")
    model = VisibleModels(args.models.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [Path(match) for pattern in args.images for match in
             (glob.glob(str(pattern)) if any(char in str(pattern) for char in "*?[") else [str(pattern)])]
    if not paths:
        parser.error("No images match the supplied paths")
    for path in paths:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Cannot read {path}", file=sys.stderr)
            continue
        if roi and (roi[2] > image.shape[1] or roi[3] > image.shape[0]):
            parser.error(f"--roi falls outside {path.name} ({image.shape[1]}x{image.shape[0]})")
        width, height = image.shape[1], image.shape[0]
        regions = [roi or (0, 0, width, height)]
        if args.tiles:
            tile_width, tile_height = width // 2, height // 2
            if min(tile_width, tile_height) < 128:
                parser.error(f"--tiles needs an image of at least 256x256: {path.name}")
            xs = (0, (width - tile_width) // 2, width - tile_width)
            ys = (0, (height - tile_height) // 2, height - tile_height)
            regions.extend((x, y, x + tile_width, y + tile_height) for y in ys for x in xs)
        result = None
        all_assets = []
        elapsed_ms = 0.0
        for x0, y0, x1, y1 in regions:
            current = model.inspect(image[y0:y1, x0:x1])
            result = current
            elapsed_ms += current["inference_ms"]
            for item in current["assets"]:
                bx0, by0, bx1, by1 = item["bbox_xyxy"]
                item["bbox_xyxy"] = [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0]
                all_assets.append(item)
        if args.tiles:
            kept = []
            for label in sorted({item["asset"] for item in all_assets}):
                group = [item for item in all_assets if item["asset"] == label]
                boxes = [[a, b, c - a, d - b] for item in group for a, b, c, d in [item["bbox_xyxy"]]]
                scores = [item["confidence"] for item in group]
                indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.45)
                kept.extend(group[int(index)] for index in np.asarray(indices).reshape(-1))
            all_assets = sorted(kept, key=lambda item: item["confidence"], reverse=True)
        result["assets"] = all_assets
        result["inference_ms"] = round(elapsed_ms, 1)
        result["passes"] = len(regions)
        result["roi_xyxy"] = list(roi) if roi else None
        result["image_size"] = [image.shape[1], image.shape[0]]
        annotated = image.copy()
        for item in result["assets"]:
            x0, y0, x1, y1 = item["bbox_xyxy"]
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 210, 255), 3)
            label = f'{item["asset"]} {item["confidence"]:.2f}'
            cv2.putText(annotated, label, (x0, max(20, y0 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2)
        output = args.out / path.stem
        (output.with_suffix(".json")).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ok, encoded = cv2.imencode(".jpg", annotated)
        if not ok:
            raise RuntimeError(f"Cannot encode {path}")
        encoded.tofile(str(output.with_suffix(".jpg")))
        print(f'{path.name}: {len(result["assets"])} candidates, {result["inference_ms"]} ms')


if __name__ == "__main__":
    main()
