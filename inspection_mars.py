"""Read the Mars infrared USB preview with its observed 640x512 format."""

import ctypes
import time

import numpy as np

VID = 0x04B4
PID = 0xF7F7
INTERFACE = 0
ENDPOINT = 0x81
SOURCE = "usb:04b4:f7f7"
WIDTH = 640
HEIGHT = 512
PIXELS = WIDTH * HEIGHT
FRAME_BYTES = PIXELS * 2
PACKET_PIXELS = 256
USB_TIMEOUT = -7


def frame_start(raw):
    """Locate the periodic first scanline on a USB packet boundary."""
    samples = np.frombuffer(raw, dtype=np.uint8)
    frames = samples.size // FRAME_BYTES
    if frames < 3 or np.any(samples[::2] != 128):
        raise ValueError("Unexpected Mars infrared preview format")
    luminance = samples[1:frames * FRAME_BYTES:2].reshape(frames, PIXELS).astype(np.int16)
    vertical = np.mean(np.abs(luminance - np.roll(luminance, WIDTH, axis=1)), axis=0)
    prefix = np.r_[0, np.cumsum(np.r_[vertical, vertical[:WIDTH]])]
    candidates = np.arange(0, PIXELS, PACKET_PIXELS)
    scores = (prefix[candidates + WIDTH] - prefix[candidates]) / WIDTH
    winner = int(np.argmax(scores))
    if scores[winner] < max(3, 2.5 * float(np.percentile(scores, 95))):
        raise ValueError("Could not locate a stable Mars frame boundary")
    pixels = int(candidates[winner])
    horizontal = np.mean(np.abs(luminance - np.roll(luminance, 1, axis=1)).reshape(-1, WIDTH), axis=0)
    # A strong left/right seam gives a second check on the detected pixel phase.
    row_start = int(horizontal.argmax())
    if horizontal[row_start] > max(3, 3 * float(np.median(horizontal))) and pixels % WIDTH != row_start:
        raise ValueError("Mars scanline and frame boundaries disagree")
    return pixels * 2


class MarsCapture:
    def __init__(self):
        self.context = None
        self.device = None
        self.claimed = False
        self.buffer = ctypes.create_string_buffer(512 * 1024)
        self.pending = bytearray()
        self.frame = None

    def open(self):
        usb = ctypes.CDLL("libusb-1.0.so.0")
        self.usb = usb
        void = ctypes.c_void_p
        for name, arguments, result in (
            ("init", [ctypes.POINTER(void)], ctypes.c_int),
            ("exit", [void], None),
            ("open_device_with_vid_pid", [void, ctypes.c_uint16, ctypes.c_uint16], void),
            ("close", [void], None),
            ("kernel_driver_active", [void, ctypes.c_int], ctypes.c_int),
            ("claim_interface", [void, ctypes.c_int], ctypes.c_int),
            ("release_interface", [void, ctypes.c_int], ctypes.c_int),
            ("bulk_transfer", [void, ctypes.c_ubyte, void, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_int), ctypes.c_uint], ctypes.c_int),
            ("error_name", [ctypes.c_int], ctypes.c_char_p),
        ):
            function = getattr(usb, "libusb_" + name)
            function.argtypes = arguments
            function.restype = result
        context = void()
        status = usb.libusb_init(ctypes.byref(context))
        if status:
            raise OSError(f"Could not initialize Mars USB ({status})")
        self.context = context
        self.device = usb.libusb_open_device_with_vid_pid(context, VID, PID)
        if not self.device:
            raise OSError("Mars infrared camera is absent or USB access was denied")
        if usb.libusb_kernel_driver_active(self.device, INTERFACE) != 0:
            raise OSError("Mars USB interface is already managed by a kernel driver")
        status = usb.libusb_claim_interface(self.device, INTERFACE)
        if status:
            raise OSError(f"Could not claim Mars USB interface ({self._error(status)})")
        self.claimed = True
        self._fill(4 * FRAME_BYTES)
        del self.pending[:frame_start(self.pending)]

    def _error(self, status):
        return self.usb.libusb_error_name(status).decode("ascii", "replace")

    def _fill(self, size):
        deadline = time.monotonic() + 4
        while len(self.pending) < size:
            if time.monotonic() >= deadline:
                raise TimeoutError("Mars infrared frame did not complete")
            received = ctypes.c_int()
            result = self.usb.libusb_bulk_transfer(self.device, ENDPOINT, self.buffer,
                                                   len(self.buffer), ctypes.byref(received), 750)
            if result not in (0, USB_TIMEOUT) or received.value == 0:
                raise OSError(f"Mars USB stream stopped ({self._error(result)})")
            if received.value % (PACKET_PIXELS * 2):
                raise OSError("Incomplete Mars USB packet")
            self.pending.extend(self.buffer.raw[:received.value])

    def grab(self):
        self._fill(FRAME_BYTES)
        frame = np.frombuffer(bytes(self.pending[:FRAME_BYTES]), dtype=np.uint8)
        del self.pending[:FRAME_BYTES]
        if np.any(frame[::2] != 128):
            raise OSError("Mars USB preview format changed")
        self.frame = frame[1::2].reshape(HEIGHT, WIDTH).copy()
        return True

    def retrieve(self):
        return self.frame is not None, self.frame

    def release(self):
        if self.device:
            if self.claimed:
                self.usb.libusb_release_interface(self.device, INTERFACE)
            self.usb.libusb_close(self.device)
            self.device = None
        if self.context is not None:
            self.usb.libusb_exit(self.context)
            self.context = None
