"""On-device evidence bundles and format shared with the ground receiver."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "tower-inspection/1"
MANIFEST = "record.json"
ROLES = ("visible", "infrared", "ultraviolet")
IMAGE_NAMES = {f"{role}.{ext}" for role in ROLES for ext in ("jpg", "png")}
GIB = 1024 ** 3
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def capture_utc():
    now = datetime.now(timezone.utc)
    return now.isoformat(timespec="milliseconds") if now.year >= 2024 else None


def event_id_supported(event_id):
    return isinstance(event_id, str) and re.fullmatch(r"[a-f0-9]{32}", event_id) is not None


def read_manifest(data, event_id):
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("Manifest is too large")
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported inspection record format")
    if manifest.get("id") != event_id or not event_id_supported(event_id):
        raise ValueError("Inspection record ID does not match its directory")
    if manifest.get("kind") not in ("sample", "anomaly_candidate") or not isinstance(manifest.get("mission"), str):
        raise ValueError("Missing record type or mission name")
    images = manifest.get("files")
    if not isinstance(images, list) or not 1 <= len(images) <= len(ROLES):
        raise ValueError("Invalid image list")
    names = set()
    for image in images:
        if not isinstance(image, dict):
            raise ValueError("Invalid image entry")
        name = image.get("name")
        size = image.get("bytes")
        digest = image.get("sha256")
        if not isinstance(name, str) or name not in IMAGE_NAMES or name in names:
            raise ValueError("Invalid or duplicate evidence filename")
        if type(size) is not int or not 1 <= size <= MAX_IMAGE_BYTES:
            raise ValueError("Invalid evidence file size")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid evidence hash")
        names.add(name)
    return manifest


class Outbox:
    def __init__(self, directory, max_gib, min_free_gib):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit = int(max_gib * GIB)
        self.reserve = int(min_free_gib * GIB)
        self.bytes = sum(path.stat().st_size for path in self.directory.glob("*/*")
                         if path.is_file())

    def publish(self, record, files):
        event_id = uuid.uuid4().hex
        entries = [
            {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        ]
        manifest = dict(record, schema=SCHEMA, id=event_id, files=entries)
        body = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        read_manifest(body, event_id)
        size = len(body) + sum(item["bytes"] for item in entries)
        if self.bytes + size > self.limit or shutil.disk_usage(self.directory).free < self.reserve + size:
            raise OSError("Inspection storage quota or free-space reserve reached")

        with tempfile.TemporaryDirectory(dir=self.directory, prefix=f".{event_id}.") as stage:
            stage = Path(stage)
            for name, data in {**files, MANIFEST: body}.items():
                with (stage / name).open("wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.rename(stage, self.directory / event_id)
        self.bytes += size
        return event_id
