# cython: annotation_typing=False
"""Spot preemption and maintenance signals."""

from __future__ import annotations

import sys
import threading
from typing import Callable, Optional
import urllib.error
import urllib.request


_GCP_PREEMPTED_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"
_GCP_MAINTENANCE_URL: str = "http://metadata.google.internal/computeMetadata/v1/instance/maintenance-event"


def _probe_gcp_preempted_metadata(timeout_s: float = 0.5) -> Optional[bool]:
    """Query GCE/TPU metadata server once.

    Returns:
      - `True` if GCP signaled Spot preemption (`preempted=TRUE`) or host termination (`TERMINATE_ON_HOST_MAINTENANCE`)
      - `False` if running on GCP and healthy
      - `None` if metadata server is unreachable (off-GCP host / unit test)
    """
    req = urllib.request.Request(
        _GCP_PREEMPTED_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read(32).decode("utf-8", errors="ignore").strip().upper()
            if body == "TRUE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        return None
    mreq = urllib.request.Request(
        _GCP_MAINTENANCE_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(mreq, timeout=timeout_s) as resp:
            mbody = resp.read(64).decode("utf-8", errors="ignore").strip().upper()
            if mbody == "TERMINATE_ON_HOST_MAINTENANCE":
                return True
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return False


class _GCPPreemptionWatcher:
    """Lightweight 1s daemon polling GCP's 30-second Spot preemption notice.

    Auto-disables cleanly on the very first unreachable probe when running off-GCP
    so local dev/tests incur zero background polling overhead or error logs.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_s: float = 1.0,
        probe_fn: Callable[[], Optional[bool]] = _probe_gcp_preempted_metadata,
    ) -> None:
        self._probe_fn = probe_fn
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._stop_ev = threading.Event()
        self._lock = threading.Lock()
        self._preempted: bool = False
        self._draining: bool = False
        self._on_gcp: Optional[bool] = None
        self._thread: Optional[threading.Thread] = None
        if enabled:
            self._thread = threading.Thread(
                target=self._run, name="torad-tpu-gcp-preempt", daemon=True
            )
            self._thread.start()

    @property
    def preempted(self) -> bool:
        with self._lock:
            return self._preempted

    @property
    def draining(self) -> bool:
        with self._lock:
            return self._draining

    def mark_draining(self, *, preempted: bool = False) -> None:
        with self._lock:
            self._draining = True
            if preempted:
                self._preempted = True

    def stop(self) -> None:
        self._stop_ev.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        consecutive_misses = 0
        while not self._stop_ev.is_set():
            res = self._probe_fn()
            if res is None:
                if self._on_gcp is None:
                    # Off-GCP machine (Mac/Linux dev box or test): stop polling immediately.
                    self._on_gcp = False
                    return
                consecutive_misses += 1
                if consecutive_misses >= 10:
                    return
            else:
                self._on_gcp = True
                consecutive_misses = 0
                if res:
                    self.mark_draining(preempted=True)
                    print(
                        "[torad-tpu-serve] GCP Spot preemption notice received! "
                        "Marking /health=503 draining while finishing in-flight requests.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return
            self._stop_ev.wait(self._poll_interval_s)
