"""Visible asset recognition and signal analysis for calibrated cameras."""

import ast
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


def _labels(session):
    serialized = session.get_modelmeta().custom_metadata_map.get("names", "")
    if len(serialized) > 8192 or not serialized:
        raise ValueError("Detector requires class names in its ONNX metadata")
    labels = ast.literal_eval(serialized)
    if not isinstance(labels, dict) or sorted(labels) != list(range(len(labels))):
        raise ValueError("Invalid detector class order")
    return {index: str(label) for index, label in labels.items()}


def _square(image, size):
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + resized_height, left:left + resized_width] = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    return canvas, scale, left, top


def _input(color_image):
    return np.ascontiguousarray(color_image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def _key(label):
    return "-".join(label.lower().replace("_", " ").replace("-", " ").split())


class VisibleModels:
    def __init__(self, settings_path):
        import onnxruntime as ort

        settings_path = Path(settings_path)
        self.settings = json.loads(settings_path.read_text(encoding="utf-8"))
        self.name = self.settings["name"]
        self.profile = self.settings["use"]
        if self.profile not in {"research", "authorized"}:
            raise ValueError("Model use must be research or authorized")
        self.size = int(self.settings.get("input_size", 640))
        self.asset_threshold = float(self.settings.get("asset_confidence", 0.40))
        self.condition_threshold = float(self.settings.get("condition_confidence", 0.75))
        self.max_objects = int(self.settings.get("max_objects", 20))
        self.max_crops = int(self.settings.get("max_condition_crops", 8))
        if not 128 <= self.size <= 2048 or not 1 <= self.max_objects <= 100 or not 0 <= self.max_crops <= self.max_objects:
            raise ValueError("Invalid model size or detection limit")
        if not 0 < self.asset_threshold < 1 or not 0.5 <= self.condition_threshold <= 1:
            raise ValueError("Invalid model confidence settings")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(self.settings.get("cpu_threads", 3))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        provider = ["CPUExecutionProvider"]
        self.detector = ort.InferenceSession(str(settings_path.parent / self.settings["detector"]),
                                            sess_options=options, providers=provider)
        self.asset_labels = _labels(self.detector)
        self.classifier = None
        self.conditions = {}
        if self.settings.get("condition_model"):
            self.classifier = ort.InferenceSession(str(settings_path.parent / self.settings["condition_model"]),
                                                  sess_options=options, providers=provider)
            class_names = json.loads((settings_path.parent / self.settings["condition_labels"]).read_text(encoding="utf-8"))
            if not isinstance(class_names, list) or not class_names:
                raise ValueError("Condition class file must list labels in output order")
            self.condition_count = len(class_names)
            for index, value in enumerate(class_names):
                asset, delimiter, condition = value.partition("__")
                if not delimiter or not condition:
                    raise ValueError(f"Invalid condition label {value!r}")
                self.conditions.setdefault(_key(asset), []).append((index, condition))
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def inspect(self, frame):
        started = time.perf_counter()
        image, scale, left, top = _square(frame, self.size)
        rows = self.detector.run(None, {self.detector.get_inputs()[0].name: _input(image)})[0]
        expected = 4 + len(self.asset_labels)
        if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[1] != expected:
            raise ValueError(f"Expected YOLO output [1, {expected}, anchors], received {rows.shape}")
        rows = rows[0].T
        classes = rows[:, 4:].argmax(axis=1)
        confidence = rows[np.arange(len(rows)), classes + 4]
        indices = np.flatnonzero(np.isfinite(rows).all(axis=1) & (confidence >= self.asset_threshold))
        # Limit NMS work in highly cluttered views.
        indices = indices[np.argsort(confidence[indices])[::-1][:400]]
        height, width = frame.shape[:2]
        boxes = []
        scores = []
        kinds = []
        for index in indices:
            cx, cy, w, h = rows[index, :4]
            x0 = max(0, min(width, math.floor((cx - w / 2 - left) / scale)))
            y0 = max(0, min(height, math.floor((cy - h / 2 - top) / scale)))
            x1 = max(0, min(width, math.ceil((cx + w / 2 - left) / scale)))
            y1 = max(0, min(height, math.ceil((cy + h / 2 - top) / scale)))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                boxes.append([x0, y0, x1 - x0, y1 - y0])
                scores.append(float(confidence[index]))
                kinds.append(int(classes[index]))
        selected = []
        for kind in set(kinds):
            candidates = [index for index, value in enumerate(kinds) if value == kind]
            kept = cv2.dnn.NMSBoxes([boxes[index] for index in candidates],
                                    [scores[index] for index in candidates], self.asset_threshold, 0.45)
            selected.extend(candidates[int(index)] for index in np.asarray(kept).reshape(-1))
        selected.sort(key=scores.__getitem__, reverse=True)

        results = []
        classified = 0
        for index in selected[:self.max_objects]:
            x, y, w, h = boxes[index]
            asset = self.asset_labels[kinds[index]]
            detection = {"asset": asset, "confidence": round(scores[index], 4),
                         "bbox_xyxy": [x, y, x + w, y + h], "condition": "unassessed"}
            classes_for_asset = self.conditions.get(_key(asset))
            if classes_for_asset and classified < self.max_crops:
                detection.update(self._condition(frame[y:y + h, x:x + w], classes_for_asset))
                classified += 1
            results.append(detection)
        return {
            "model": self.name, "model_use": self.profile, "model_revision": self.settings.get("revision"),
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
            "assets": results,
        }

    def _condition(self, crop, labels):
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
        tensor = (_input(crop) - self.mean) / self.std
        logits = self.classifier.run(None, {self.classifier.get_inputs()[0].name: tensor})[0].reshape(-1)
        if logits.size != self.condition_count or not np.isfinite(logits).all():
            raise ValueError("Unexpected condition classifier output")
        scores = logits[[index for index, _ in labels]]
        scores = np.exp(scores - scores.max())
        probabilities = scores / scores.sum()
        best = int(probabilities.argmax())
        label = labels[best][1]
        confidence = float(probabilities[best])
        return {"condition": label if confidence >= self.condition_threshold else "review",
                "condition_candidate": label, "condition_confidence": round(confidence, 4),
                "anomaly": confidence >= self.condition_threshold and _key(label) not in {"normal", "good", "healthy"}}


class SpectralRule:
    """Evaluate calibrated thermal counts or a UV-only monochrome stream."""

    def __init__(self, role, settings):
        self.role = role
        self.settings = settings
        if settings.get("mode") != {"infrared": "radiometric_u16", "ultraviolet": "uv_mono"}[role]:
            raise ValueError(f"Capture format and analysis mode must be confirmed for {role}")
        self.required = int(settings["consecutive_frames"])
        self.min_area = int(settings["min_area_px"])
        if self.required < 1 or self.min_area < 1 or not settings.get("calibration_id"):
            raise ValueError(f"Missing thresholds or calibration identifier for {role}")
        self.hits = 0

    def inspect(self, image):
        origin_x = origin_y = 0
        if "roi_xywh" in self.settings:
            origin_x, origin_y, width, height = map(int, self.settings["roi_xywh"])
            if min(origin_x, origin_y) < 0 or min(width, height) < 1 or origin_x + width > image.shape[1] or origin_y + height > image.shape[0]:
                raise ValueError(f"{self.role} analysis region falls outside the image")
            image = image[origin_y:origin_y + height, origin_x:origin_x + width]
        if image.ndim != 2:
            raise ValueError(f"{self.role} analysis requires a verified monochrome input")
        if self.role == "infrared":
            if image.dtype != np.uint16:
                raise ValueError("Radiometric analysis requires original 16-bit thermal samples")
            scale = float(self.settings["scale_c_per_count"])
            offset = float(self.settings["offset_c"])
            if not math.isfinite(scale) or not math.isfinite(offset) or scale <= 0:
                raise ValueError("Invalid radiometric calibration")
            values = image.astype(np.float32) * scale + offset
            background = float(np.median(values))
            threshold = max(float(self.settings["min_apparent_c"]),
                            background + float(self.settings["min_delta_c"]))
            details = {"background_apparent_c": round(background, 2),
                       "peak_apparent_c": round(float(values.max()), 2),
                       "threshold_apparent_c": round(threshold, 2)}
        else:
            if image.dtype not in (np.uint8, np.uint16):
                raise ValueError("UV analysis requires a UV-only 8-bit or 16-bit stream")
            values = image
            threshold = int(self.settings["signal_threshold"])
            details = {"peak_raw_signal": int(image.max()), "threshold_raw_signal": threshold}

        mask = (values >= threshold).astype(np.uint8)
        count, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidate = None
        if count > 1:
            largest = components[1 + np.argmax(components[1:, cv2.CC_STAT_AREA])]
            x, y, width, height, area = map(int, largest)
            if area >= self.min_area:
                candidate = {"bbox_xyxy": [x + origin_x, y + origin_y,
                                           x + width + origin_x, y + height + origin_y],
                             "area_px": area}
        self.hits = self.hits + 1 if candidate is not None else 0
        return dict(details, region=candidate, consecutive_frames=self.hits,
                    calibration_id=self.settings["calibration_id"], anomaly=self.hits >= self.required)
