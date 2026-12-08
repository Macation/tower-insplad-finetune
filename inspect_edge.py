"""Capture configured cameras, run onboard inspection, and spool evidence."""

import argparse
import fcntl
import json
import logging
import math
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from inspection_mars import HEIGHT as MARS_HEIGHT, SOURCE as MARS_SOURCE, WIDTH as MARS_WIDTH, MarsCapture
from inspection_records import Outbox, ROLES, capture_utc
from inspection_preview import camera_lease, forward_preview, preview_stdio, serve_preview, stream_preview
from inspection_vision import SpectralRule, VisibleModels

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("tower_inspection")


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    sequence: int
    monotonic_ns: int
    utc: str | None


class Camera(threading.Thread):
    def __init__(self, role, spec, stop):
        super().__init__(name=f"camera-{role}", daemon=True)
        self.role = role
        self.spec = spec
        self.stop = stop
        self.latest = None
        self.frames = 0
        self.error = "waiting for camera"

    def _open(self, capture):
        if self.spec["driver"] == "mars_usb":
            capture.open()
            return
        backend = {"v4l2": cv2.CAP_V4L2, "gstreamer": cv2.CAP_GSTREAMER}[self.spec["driver"]]
        if not capture.open(self.spec["source"], backend):
            raise OSError(f"Cannot open {self.spec['source']}")
        if self.spec["driver"] == "v4l2":
            fourcc = self.spec.get("fourcc")
            if fourcc:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.spec["width"])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.spec["height"])
            capture.set(cv2.CAP_PROP_FPS, self.spec["fps"])
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.spec["format"] != "bgr8":
                if not fourcc or int(capture.get(cv2.CAP_PROP_FOURCC)) != cv2.VideoWriter_fourcc(*fourcc):
                    raise ValueError("Camera did not negotiate the configured raw format")
                if not capture.set(cv2.CAP_PROP_CONVERT_RGB, 0):
                    raise ValueError("Camera backend cannot preserve raw samples")

    def _validate_image(self, image):
        image_format = self.spec["format"]
        if image_format == "bgr8":
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("Expected an 8-bit BGR frame")
            return image
        shape = (self.spec["height"], self.spec["width"])
        dtype = np.dtype("<u2" if image_format == "gray16" else "u1")
        if image.ndim == 2 and image.shape == shape and image.dtype == dtype:
            return image
        if self.spec["driver"] == "v4l2" and image.ndim == 2 and image.dtype == np.uint8:
            if image.nbytes == math.prod(shape) * dtype.itemsize:
                return np.ascontiguousarray(image).view(dtype).reshape(shape)
        raise ValueError(f"Received {image.shape} {image.dtype}, expected {shape} {dtype}")

    def run(self):
        sample_period = 1 / self.spec["sample_hz"]
        while not self.stop.is_set():
            capture = MarsCapture() if self.spec["driver"] == "mars_usb" else cv2.VideoCapture()
            try:
                self._open(capture)
                next_sample = 0.0
                while not self.stop.is_set():
                    if not capture.grab():
                        raise OSError("No frame received")
                    now = time.monotonic()
                    if now < next_sample:
                        continue
                    ok, image = capture.retrieve()
                    if not ok or image is None:
                        raise OSError("Frame retrieval failed")
                    image = self._validate_image(image)
                    self.frames += 1
                    self.latest = Frame(image, self.frames, time.monotonic_ns(), capture_utc())
                    self.error = None
                    next_sample = now + sample_period
            except (OSError, ValueError, cv2.error) as error:
                message = str(error)
                if message != self.error:
                    LOG.warning("%s: %s", self.role, message)
                self.error = message
                self.latest = None
            finally:
                capture.release()
            self.stop.wait(1.5)


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config["cameras"]) != set(ROLES):
        raise ValueError("Camera configuration must contain visible, infrared and ultraviolet")
    seen_sources = set()
    for role, spec in config["cameras"].items():
        if not spec["enabled"]:
            continue
        if spec["driver"] not in {"v4l2", "gstreamer", "mars_usb"} or not spec["source"]:
            raise ValueError(f"Specify a supported driver and source for {role}")
        if spec["driver"] == "mars_usb":
            dimensions = spec["width"], spec["height"], spec["format"]
            if role != "infrared" or spec["source"] != MARS_SOURCE or dimensions != (MARS_WIDTH, MARS_HEIGHT, "gray8"):
                raise ValueError("Mars USB requires the 640x512 gray8 infrared profile")
        if spec["source"] in seen_sources:
            raise ValueError("Each camera needs a distinct capture source")
        seen_sources.add(spec["source"])
        if spec["format"] not in {"bgr8", "gray8", "gray16"} or not 0 < spec["sample_hz"] <= 30:
            raise ValueError(f"Invalid capture format or sample rate for {role}")
        if role == "visible" and spec["format"] != "bgr8":
            raise ValueError("Visible inference accepts BGR frames")
        if spec.get("fourcc") and len(spec["fourcc"]) != 4:
            raise ValueError("FourCC must have exactly four characters")
    for key in ("snapshot_seconds", "inference_seconds", "event_cooldown_seconds",
                "context_skew_ms", "archive_gib", "keep_free_gib"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    return config


def encode(image):
    if image.ndim == 2:
        extension = ".png"
        parameters = [cv2.IMWRITE_PNG_COMPRESSION, 2]
    else:
        extension = ".jpg"
        parameters = [cv2.IMWRITE_JPEG_QUALITY, 88]
    ok, compressed = cv2.imencode(extension, image, parameters)
    if not ok:
        raise OSError("Unable to encode an evidence image")
    return extension, compressed.tobytes()


def publish(outbox, args, settings, frames, reference, analyses, cameras, source, label=None):
    media = {}
    states = {}
    selected_analyses = {}
    for role in ROLES:
        frame = frames.get(role)
        if frame is None:
            if source == "replay":
                states[role] = {"state": "not_in_replay"}
            elif role in cameras:
                states[role] = {"state": "unavailable", "detail": cameras[role].error}
            else:
                states[role] = {"state": "disabled", "detail": settings["cameras"][role].get("note")}
            continue
        skew = (frame.monotonic_ns - reference.monotonic_ns) / 1_000_000
        if abs(skew) > settings["context_skew_ms"]:
            states[role] = {"state": "outside_time_window", "skew_ms": round(skew, 3)}
            continue
        extension, compressed = encode(frame.image)
        name = role + extension
        media[name] = compressed
        states[role] = {
            "state": "captured", "file": name, "utc": frame.utc,
            "monotonic_ns": frame.monotonic_ns, "skew_ms": round(skew, 3),
            "sequence": frame.sequence, "size": list(frame.image.shape[:2][::-1]),
            "dtype": str(frame.image.dtype),
        }
        finding = analyses.get(role)
        if finding is not None and finding[0] == frame.sequence:
            selected_analyses[role] = finding[1]
    has_candidate = any(data.get("anomaly") for data in selected_analyses.values())
    kind = "anomaly_candidate" if has_candidate else "sample"
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    record = {
        "kind": kind, "source": source, "input_name": label,
        "mission": args.mission, "tower": args.tower,
        "capture_utc": reference.utc, "clock_set": reference.utc is not None,
        "boot_id": boot_id, "capture_monotonic_ns": reference.monotonic_ns,
        "cameras": states, "analysis": selected_analyses,
    }
    event = outbox.publish(record, media)
    visible = selected_analyses.get("visible", {})
    LOG.info("%s %s %s %s", kind, event, label or ",".join(media), json.dumps({
        "assets": len(visible.get("assets", [])),
        "rgb_ms": visible.get("inference_ms"),
        "findings": [item.get("condition_candidate") for item in visible.get("assets", []) if item.get("anomaly")],
    }))
    return event


def inspect_visible(model, frame):
    result = model.inspect(frame.image)
    result["anomaly"] = any(item.get("anomaly") for item in result["assets"])
    return result


def replay(args, settings, outbox, model):
    for sequence, path in enumerate(args.replay, start=1):
        # imdecode also accepts paths with Unicode characters on Windows.
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode {path}")
        frame = Frame(image, sequence, time.monotonic_ns(), capture_utc())
        analyses = {"visible": (sequence, inspect_visible(model, frame))} if model else {}
        publish(outbox, args, settings, {"visible": frame}, frame, analyses, {}, "replay", path.name)


def camera_sources(settings, stop):
    return {
        role: Camera(role, spec, stop) for role, spec in settings["cameras"].items() if spec["enabled"]
    }


def preview(settings):
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    write = preview_stdio(stop)
    try:
        if forward_preview(write, stop):
            return
        with camera_lease():
            cameras = camera_sources(settings, stop)
            with serve_preview(cameras, settings, stop, "preview"):
                for camera in cameras.values():
                    camera.start()
                try:
                    stream_preview(write, cameras, settings, stop, "preview")
                finally:
                    stop.set()
                    for camera in cameras.values():
                        camera.join(timeout=1)
    except (BrokenPipeError, ConnectionResetError):
        return


def collect(args, settings, outbox, model):
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    cameras = camera_sources(settings, stop)
    if not cameras or (args.require_all and len(cameras) != len(ROLES)):
        raise ValueError("Required camera sources are not enabled")
    rules = {
        role: SpectralRule(role, settings["cameras"][role]["analysis"])
        for role in ("infrared", "ultraviolet")
        if role in cameras and settings["cameras"][role].get("analysis")
    }
    with camera_lease(), serve_preview(cameras, settings, stop, "recording"):
        run_collection(args, settings, outbox, model, cameras, rules, stop)


def run_collection(args, settings, outbox, model, cameras, rules, stop):
    LOG.info("Mission %s, capture=%s, model=%s", args.mission, ",".join(cameras),
             model.name if model else "capture only")
    for camera in cameras.values():
        camera.start()
    started = time.monotonic()
    next_snapshot = next_inference = started
    next_event = dict.fromkeys(ROLES, started)
    analyses = {}
    count = 0
    try:
        while not stop.wait(0.04):
            now = time.monotonic()
            if args.duration is not None and now - started >= args.duration:
                break
            frames = {role: camera.latest for role, camera in cameras.items()}
            cutoff = time.monotonic_ns() - 1_000_000_000
            frames = {role: frame for role, frame in frames.items()
                      if frame is not None and frame.monotonic_ns >= cutoff}
            if args.require_all and now - started > 10 and len(frames) != len(ROLES):
                raise OSError("A required camera has no current frame")
            if not frames:
                continue
            triggers = []
            visible = frames.get("visible")
            if model and visible is not None and (now >= next_inference or now >= next_snapshot):
                previous = analyses.get("visible")
                if previous is None or previous[0] != visible.sequence:
                    analyses["visible"] = (visible.sequence, inspect_visible(model, visible))
                next_inference = now + settings["inference_seconds"]
                if analyses["visible"][1]["anomaly"] and now >= next_event["visible"]:
                    triggers.append(("visible", visible))
            for role, rule in rules.items():
                frame = frames.get(role)
                if frame is None:
                    rule.hits = 0
                    continue
                previous = analyses.get(role)
                if previous and previous[0] == frame.sequence:
                    continue
                result = rule.inspect(frame.image)
                analyses[role] = (frame.sequence, result)
                if result["anomaly"] and now >= next_event[role]:
                    triggers.append((role, frame))
            if triggers:
                while triggers:
                    _, reference = max(triggers, key=lambda item: item[1].monotonic_ns)
                    publish(outbox, args, settings, frames, reference, analyses, cameras, "live")
                    count += 1
                    separate = []
                    for role, frame in triggers:
                        if abs(frame.monotonic_ns - reference.monotonic_ns) <= settings["context_skew_ms"] * 1_000_000:
                            next_event[role] = now + settings["event_cooldown_seconds"]
                        else:
                            separate.append((role, frame))
                    triggers = separate
                next_snapshot = now + settings["snapshot_seconds"]
            elif now >= next_snapshot:
                reference = max(frames.values(), key=lambda frame: frame.monotonic_ns)
                publish(outbox, args, settings, frames, reference, analyses, cameras, "live")
                count += 1
                next_snapshot = now + settings["snapshot_seconds"]
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for camera in cameras.values():
            camera.join(timeout=1.0)
        LOG.info("Saved %d bundles, frames=%s", count, {role: camera.frames for role, camera in cameras.items()})
    if count == 0 and args.duration is not None:
        raise OSError("No evidence was captured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "inspection.json")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--outbox", type=Path, default=HERE / "data" / "ready")
    parser.add_argument("--mission")
    parser.add_argument("--tower")
    parser.add_argument("--duration", type=float, help="Stop after this number of seconds")
    parser.add_argument("--require-all", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", type=Path, nargs="+")
    modes.add_argument("--preview", action="store_true", help="Stream monitor frames over SSH")
    args = parser.parse_args()
    if not args.preview and not args.mission:
        parser.error("--mission is required for capture and replay")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = read_config(args.config)
        cv2.setNumThreads(1)
        if args.preview:
            preview(settings)
            return
        args.outbox.mkdir(parents=True, exist_ok=True)
        with (args.outbox / ".capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            outbox = Outbox(args.outbox, settings["archive_gib"], settings["keep_free_gib"])
            model = VisibleModels(args.models) if args.models else None
            if args.replay:
                replay(args, settings, outbox, model)
            else:
                collect(args, settings, outbox, model)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Inspection stopped: {error}") from error


if __name__ == "__main__":
    main()
