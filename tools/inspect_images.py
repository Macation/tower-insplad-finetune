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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models-insplad-desktop.json")
    parser.add_argument("--out", type=Path, default=Path("review-output"))
    args = parser.parse_args()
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
        result = model.inspect(image)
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
