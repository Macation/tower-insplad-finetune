"""Live frame transport shared by the Jetson and the Windows monitor."""

import json
import os
import select
import socket
import socketserver
import struct
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from inspection_records import ROLES

ADDRESS = Path(__file__).resolve().parent / "data" / "preview.sock"
HEADER = struct.Struct("!I")
MAX_HEADER_BYTES = 16_384
MAX_IMAGE_BYTES = 2 * 1024 * 1024
FRAME_PERIOD = 0.2


@contextmanager
def camera_lease():
    import fcntl

    ADDRESS.parent.mkdir(parents=True, exist_ok=True)
    with ADDRESS.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise OSError("Cameras are in use. Close the monitor, start collection, then reopen the monitor.") from error
        yield


def _encode(image):
    height, width = image.shape[:2]
    scale = min(1, 864 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        ok, compressed = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        ok, compressed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok or compressed.nbytes > MAX_IMAGE_BYTES:
        raise ValueError("Could not encode preview image")
    return compressed.tobytes()


def stream_preview(write, cameras, settings, stop, mode):
    cache = {}
    while not stop.is_set():
        started = time.monotonic()
        cutoff = time.monotonic_ns() - 1_250_000_000
        statuses = {}
        payloads = []
        for role in ROLES:
            camera = cameras.get(role)
            if camera is None:
                statuses[role] = {"state": "disabled", "bytes": 0}
                continue
            frame = camera.latest
            if frame is None or frame.monotonic_ns < cutoff:
                state = "waiting" if camera.frames == 0 and camera.error == "waiting for camera" else "unavailable"
                statuses[role] = {"state": state, "bytes": 0}
                continue
            if role not in cache or cache[role][0] != frame.sequence:
                cache[role] = (frame.sequence, _encode(frame.image))
            payload = cache[role][1]
            statuses[role] = {
                "state": "live", "bytes": len(payload),
                "width": frame.image.shape[1], "height": frame.image.shape[0],
                "monotonic_ns": frame.monotonic_ns, "utc": frame.utc,
            }
            payloads.append(payload)
        meta = json.dumps({
            "version": 1, "mode": mode, "cameras": statuses,
            "context_skew_ms": settings["context_skew_ms"],
        }, separators=(",", ":")).encode("utf-8")
        write(b"".join((HEADER.pack(len(meta)), meta, *payloads)))
        stop.wait(max(0, FRAME_PERIOD - (time.monotonic() - started)))


def _read_exact(reader, size):
    data = reader.read(size)
    if len(data) != size:
        raise EOFError("Jetson preview stream ended")
    return data


def read_preview(reader):
    size, = HEADER.unpack(_read_exact(reader, HEADER.size))
    if not 1 <= size <= MAX_HEADER_BYTES:
        raise ValueError("Invalid preview header size")
    meta = json.loads(_read_exact(reader, size))
    if not isinstance(meta, dict) or meta.get("version") != 1 or meta.get("mode") not in {"preview", "recording"}:
        raise ValueError("Unsupported preview format")
    if set(meta["cameras"]) != set(ROLES) or not 0 < meta["context_skew_ms"] <= 60_000:
        raise ValueError("Invalid preview camera metadata")
    images = {}
    for role in ROLES:
        status = meta["cameras"][role]
        count = status["bytes"]
        if type(count) is not int or not 0 <= count <= MAX_IMAGE_BYTES:
            raise ValueError("Invalid preview image size")
        if status["state"] != "live":
            if count or status["state"] not in {"disabled", "waiting", "unavailable"}:
                raise ValueError("Invalid preview camera state")
            continue
        if not count or min(status["width"], status["height"], status["monotonic_ns"]) <= 0:
            raise ValueError("Incomplete live camera metadata")
        encoded = np.frombuffer(_read_exact(reader, count), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if image is None or max(image.shape[:2]) > 864:
            raise ValueError("Invalid preview image")
        mono = image.ndim == 2 and image.dtype in (np.uint8, np.uint16)
        color = image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8
        if not (mono or color):
            raise ValueError("Unsupported preview image format")
        images[role] = image
    return meta, images


@contextmanager
def serve_preview(cameras, settings, stop, mode):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(2)
            try:
                stream_preview(self.wfile.write, cameras, settings, stop, mode)
            except (OSError, ValueError):
                pass

    if ADDRESS.is_socket():
        ADDRESS.unlink()
    with socketserver.ThreadingUnixStreamServer(str(ADDRESS), Handler) as server:
        ADDRESS.chmod(0o600)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            server.shutdown()
            worker.join()
            ADDRESS.unlink(missing_ok=True)


def forward_preview(write, stop):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        try:
            client.connect(str(ADDRESS))
        except (FileNotFoundError, ConnectionRefusedError):
            return False
        client.settimeout(2)
        while not stop.is_set():
            packet = client.recv(65_536)
            if not packet:
                break
            write(packet)
    return True


def preview_stdio(stop):
    """Stop an SSH-owned preview when the reader disconnects or stalls."""
    def watch():
        while not stop.is_set():
            readable, _, _ = select.select([sys.stdin], [], [], 5)
            if not readable or not os.read(sys.stdin.fileno(), 128):
                stop.set()
                return

    threading.Thread(target=watch, name="preview-peer", daemon=True).start()
    output = sys.stdout.fileno()
    os.set_blocking(output, False)

    def write(data):
        remaining = memoryview(data)
        while remaining:
            if stop.is_set() or not select.select([], [output], [], 2)[1]:
                raise BrokenPipeError("Preview reader unavailable")
            try:
                remaining = remaining[os.write(output, remaining):]
            except BlockingIOError:
                continue

    return write
