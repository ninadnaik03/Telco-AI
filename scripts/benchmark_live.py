"""Local one-worker metropolitan load sample. Never targets production.

Run: .venv/Scripts/python scripts/benchmark_live.py
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.live_sessions import LiveSimulationHub
from src.api.session_store import JsonSessionStore
from src.simulator.diagnostics import cached_simulator_diagnostic_model


class CountingStore(JsonSessionStore):
    def __init__(self, directory: str):
        super().__init__(directory)
        self.writes = 0

    def save(self, session):
        super().save(session)
        self.writes += 1


class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memory_mib() -> float | None:
    if os.name != "nt":
        return None
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    process_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    process_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
    process_memory.restype = wintypes.BOOL
    ok = process_memory(current(), ctypes.byref(counters), counters.cb)
    return round(counters.WorkingSetSize / 1024**2, 1) if ok else None


async def run(args: argparse.Namespace) -> list[dict[str, float | int | None]]:
    model = cached_simulator_diagnostic_model(42)
    rows = []
    with tempfile.TemporaryDirectory(prefix="telco-benchmark-") as directory:
        store = CountingStore(directory)
        hub = LiveSimulationHub(model=model, store=store,
                                checkpoint_interval_ticks=args.checkpoint_interval)
        sessions = []
        queues = []
        for target in args.counts:
            while len(sessions) < target:
                created = await hub.create_session(seed=42 + len(sessions), users=args.users,
                                                   scenario="metropolitan")
                session = hub.session(created["session_id"])
                accepted = session.accept_mission("silent-cell")
                session.mission.inspect(accepted["site_id"])
                session.mission.request("sinr_db")
                queue = await session.subscribe()
                queue.get_nowait()
                sessions.append(session)
                queues.append(queue)
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            writes_start = store.writes
            tick_durations = []
            for _ in range(args.ticks):
                started = time.perf_counter()
                await hub.advance_once()
                tick_durations.append(time.perf_counter() - started)
                for queue in queues:
                    while not queue.empty():
                        queue.get_nowait()
            elapsed = time.perf_counter() - wall_start
            cpu = time.process_time() - cpu_start
            files = list(Path(directory).glob("*.json.gz"))
            restore_start = time.perf_counter()
            restored = LiveSimulationHub(model=model, store=store)
            restored.load_sessions()
            restore_seconds = time.perf_counter() - restore_start
            rows.append({"sessions": target, "users_each": args.users,
                         "tick_wall_mean_ms": round(sum(tick_durations) / len(tick_durations) * 1000, 1),
                         "tick_wall_max_ms": round(max(tick_durations) * 1000, 1),
                         "cpu_core_percent": round(cpu / elapsed * 100, 1),
                         "working_set_mib": memory_mib(),
                         "checkpoint_total_mib": round(sum(p.stat().st_size for p in files) / 1024**2, 2),
                         "checkpoint_writes_per_tick": round((store.writes - writes_start) / args.ticks, 2),
                         "restore_ms": round(restore_seconds * 1000, 1),
                         "restored_sessions": len(restored._sessions)})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 5, 10, 20, 24])
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--users", type=int, default=240)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    arguments = parser.parse_args()
    print(json.dumps({"logical_cpus": os.cpu_count(), "samples": asyncio.run(run(arguments))}, indent=2))
