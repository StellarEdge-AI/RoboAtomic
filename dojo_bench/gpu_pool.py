"""VRAM-aware multi-GPU slot allocator for concurrent Isaac Sim rollouts."""
from __future__ import annotations

import subprocess
import threading
import time


class GpuPool:
    """Schedules concurrent simulation jobs across GPUs using live VRAM queries
    plus startup ramp reservations so multiple Isaac Sim launches never OOM.
    """

    def __init__(
        self,
        gpus: list[int],
        per_gpu: int = 4,
        *,
        core_mib: int = 13800,
        spatial_mib: int = 10500,
        core_max_per_gpu: int = 3,
        ramp_s: float = 55.0,
        stagger_s: float = 12.0,
        poll_s: float = 4.0,
    ):
        self.gpus = list(gpus)
        self.per_gpu = int(per_gpu)
        self.core_mib = int(core_mib)
        self.spatial_mib = int(spatial_mib)
        self.core_max_per_gpu = int(core_max_per_gpu)
        self.ramp_s = float(ramp_s)
        self.stagger_s = float(stagger_s)
        self.poll_s = float(poll_s)

        self.counts = {g: 0 for g in self.gpus}
        self.core_counts = {g: 0 for g in self.gpus}
        self.recent: dict[int, list[tuple[float, int]]] = {g: [] for g in self.gpus}
        self.last_start = {g: 0.0 for g in self.gpus}
        self.lock = threading.Lock()

    def _free_mib(self) -> dict[int, int]:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        return {
            int(a.strip()): int(b.strip())
            for a, b in (line.split(",") for line in out.splitlines() if line.strip())
        }

    def acquire(self, kind: str = "spatial") -> int:
        need = self.core_mib if kind == "core" else self.spatial_mib
        while True:
            with self.lock:
                free = self._free_mib()
                now = time.monotonic()
                cands = []
                for g in self.gpus:
                    self.recent[g] = [(ts, mb) for ts, mb in self.recent[g] if now - ts < self.ramp_s]
                    cap = self.core_max_per_gpu if (kind == "core" or self.core_counts[g] >= 2) else self.per_gpu
                    if self.counts[g] >= cap:
                        continue
                    eff_free = free.get(g, 0) - sum(mb for _, mb in self.recent[g])
                    if eff_free < need:
                        continue
                    if now - self.last_start[g] < self.stagger_s:
                        continue
                    cands.append((eff_free, -self.counts[g], g))
                if cands:
                    cands.sort(reverse=True)
                    gpu = cands[0][2]
                    self.counts[gpu] += 1
                    if kind == "core":
                        self.core_counts[gpu] += 1
                    self.recent[gpu].append((now, need))
                    self.last_start[gpu] = now
                    return gpu
            time.sleep(self.poll_s)

    def release(self, gpu: int, kind: str = "spatial") -> None:
        with self.lock:
            self.counts[gpu] = max(0, self.counts[gpu] - 1)
            if kind == "core":
                self.core_counts[gpu] = max(0, self.core_counts[gpu] - 1)
