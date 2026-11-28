"""GPU device creation, kept free of numpy imports so it can start as early as possible.

``start_async()`` begins creating the device on a background thread; the command line calls it
before anything else is imported, so the ~0.6 s of driver work overlaps interpreter start-up,
imports and data loading.
"""
from __future__ import annotations

import os
import sys
import threading
import time

_pending = None


class DeviceRequest:
    def __init__(self, power_preference: str = "high-performance"):
        self.power_preference = power_preference
        self.result = None
        self.error = None
        self.seconds = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.result = create_device(self.power_preference)
            self.seconds = self.result["seconds"]
        except Exception as e:      # noqa: BLE001 - re-raised by wait()
            self.error = e

    def wait(self) -> dict:
        self._thread.join()
        if self.error is not None:
            raise self.error
        return self.result


def create_device(power_preference: str = "high-performance") -> dict:
    t0 = time.perf_counter()
    if sys.platform == "win32" and "WGPU_BACKEND_TYPE" not in os.environ:
        # probing a single backend makes adapter creation noticeably faster
        os.environ["WGPU_BACKEND_TYPE"] = os.environ.get("PYARMA_WGPU_BACKEND", "Vulkan")
    import wgpu
    from . import _fastffi
    _fastffi.install()
    adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
    if adapter is None:
        raise RuntimeError("no wgpu adapter available")
    has_bc = "texture-compression-bc" in adapter.features
    device = adapter.request_device_sync(required_features=["texture-compression-bc"] if has_bc else [])
    return {"wgpu": wgpu, "adapter": adapter, "device": device, "has_bc": has_bc,
            "seconds": time.perf_counter() - t0}


def start_async() -> DeviceRequest:
    """Start (once) creating the device in the background."""
    global _pending
    if _pending is None:
        _pending = DeviceRequest()
    return _pending


def take_pending():
    """The request started by :func:`start_async`, if any (handed out once)."""
    global _pending
    p, _pending = _pending, None
    return p
