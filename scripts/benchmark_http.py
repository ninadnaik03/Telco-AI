"""Bounded local HTTP/WebSocket load sample; starts its own Uvicorn worker.

Run: .venv/Scripts/python scripts/benchmark_http.py
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import httpx
import websockets


COUNTS = (1, 5, 10, 20, 24)
USERS = 240


def process_stats(pid: int) -> tuple[float, float] | None:
    if os.name != "nt":
        return None
    command = ["powershell", "-NoProfile", "-Command",
               f"$ids=@({int(pid)}); $all=Get-CimInstance Win32_Process; "
               "for($i=0;$i -lt 4;$i++){ "
               "$kids=@($all|Where-Object {$ids -contains $_.ParentProcessId}|ForEach-Object ProcessId); "
               "$ids+=$kids }; "
               "$p=Get-Process -Id $ids|Sort-Object WorkingSet64 -Descending|Select-Object -First 1; "
               "Write-Output \"$($p.WorkingSet64),$($p.CPU)\""]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if result.returncode:
        return None
    memory, cpu = result.stdout.strip().split(",")
    return round(int(memory) / 1024**2, 1), float(cpu)


async def wait_for_ready(client: httpx.AsyncClient) -> None:
    for _ in range(90):
        try:
            if (await client.get("/v1/ready", timeout=1)).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError("local Uvicorn worker did not become ready")


async def receive_deltas(ws, count: int = 2) -> tuple[int, list[float], int]:
    ticks = []
    lags = []
    cursor = 0
    while len(ticks) < count:
        event = json.loads(await asyncio.wait_for(ws.recv(), timeout=12))
        cursor = max(cursor, event.get("sequence", 0))
        if event.get("event_type") == "StateDelta":
            ticks.append(event["tick"])
            event_at = datetime.fromisoformat(event["emitted_at_utc"])
            lags.append((datetime.now(timezone.utc) - event_at).total_seconds())
    return ticks[-1], lags, cursor


async def drain_backlog(ws) -> None:
    while True:
        try:
            await asyncio.wait_for(ws.recv(), timeout=0.02)
        except TimeoutError:
            return


async def run() -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="telco-http-benchmark-") as directory:
        with socket.socket() as bound:
            bound.bind(("127.0.0.1", 0))
            port = bound.getsockname()[1]
        env = os.environ.copy()
        env["TELCO_SESSION_STORE_DIR"] = directory
        env["TELCO_CHECKPOINT_INTERVAL_TICKS"] = "5"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.app:app",
                                   "--host", "127.0.0.1", "--port", str(port), "--workers", "1",
                                   "--log-level", "warning"], cwd=Path(__file__).resolve().parents[1],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  creationflags=flags)
        sockets = []
        results = []
        base = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(base_url=base, timeout=15,
                                         limits=httpx.Limits(max_connections=40)) as client:
                await wait_for_ready(client)
                ids = []
                for target in COUNTS:
                    while len(ids) < target:
                        response = await client.post("/v1/simulation/sessions",
                                                     json={"scenario": "metropolitan", "seed": 42 + len(ids),
                                                           "users": USERS})
                        response.raise_for_status()
                        sid = response.json()["session_id"]
                        prefix = f"/v1/simulation/sessions/{sid}"
                        accepted = await client.post(prefix + "/missions/silent-cell/accept")
                        accepted.raise_for_status()
                        inspected = await client.post(prefix + "/mission/actions",
                                                      json={"action": "inspect", "entity_id": accepted.json()["site_id"]})
                        inspected.raise_for_status()
                        requested = await client.post(prefix + "/mission/actions",
                                                      json={"action": "request", "measurement_id": "sinr_db"})
                        requested.raise_for_status()
                        ws = await websockets.connect(f"ws://127.0.0.1:{port}{prefix}/stream",
                                                      max_size=2**22)
                        initial = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                        assert initial["event_type"] == "Snapshot"
                        ids.append(sid)
                        sockets.append(ws)
                    await asyncio.gather(*(drain_backlog(ws) for ws in sockets))
                    stats_before = process_stats(server.pid)
                    started = time.perf_counter()
                    before = await asyncio.gather(*(client.get(f"/v1/simulation/sessions/{sid}") for sid in ids))
                    before_ticks = [item.json()["tick"] for item in before]
                    async def rf(sid: str):
                        mark = time.perf_counter()
                        response = await client.get(f"/v1/simulation/sessions/{sid}/heatmap/sinr_db/tile/4/4",
                                                    params={"resolution": 32})
                        return response.status_code, (time.perf_counter() - mark) * 1000
                    rf_results, stream_results = await asyncio.gather(
                        asyncio.gather(*(rf(sid) for sid in ids), return_exceptions=True),
                        asyncio.gather(*(receive_deltas(ws) for ws in sockets), return_exceptions=True))
                    after = await asyncio.gather(*(client.get(f"/v1/simulation/sessions/{sid}") for sid in ids))
                    elapsed = time.perf_counter() - started
                    after_ticks = [item.json()["tick"] for item in after]
                    stats_after = process_stats(server.pid)
                    reconnect_ok = 0
                    for index in range(max(1, target // 5)):
                        cursor = stream_results[index][2] if not isinstance(stream_results[index], Exception) else 0
                        await sockets[index].close()
                        sid = ids[index]
                        ws = await websockets.connect(
                            f"ws://127.0.0.1:{port}/v1/simulation/sessions/{sid}/stream?after_sequence={cursor}",
                            max_size=2**22)
                        try:
                            event = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                            reconnect_ok += int(event.get("sequence", 0) > cursor or event.get("resync", False))
                        except TimeoutError:
                            pass
                        sockets[index] = ws
                    rf_ok = [result[1] for result in rf_results
                             if not isinstance(result, Exception) and result[0] == 200]
                    lag_values = [lag for result in stream_results if not isinstance(result, Exception)
                                  for lag in result[1]]
                    results.append({"sessions": target, "users_each": USERS,
                                    "duration_s": round(elapsed, 2),
                                    "tick_gain_min": min(a - b for a, b in zip(after_ticks, before_ticks)),
                                    "tick_gain_max": max(a - b for a, b in zip(after_ticks, before_ticks)),
                                    "rf_success": len(rf_ok), "rf_failures": target - len(rf_ok),
                                    "rf_mean_ms": round(statistics.mean(rf_ok), 1) if rf_ok else None,
                                    "rf_max_ms": round(max(rf_ok), 1) if rf_ok else None,
                                    "stream_success": sum(not isinstance(result, Exception) for result in stream_results),
                                    "stream_lag_mean_s": round(statistics.mean(lag_values), 2) if lag_values else None,
                                    "reconnect_success": reconnect_ok,
                                    "http_failures": sum(item.status_code != 200 for item in before + after),
                                    "server_memory_mib": stats_after[0] if stats_after else None,
                                    "server_cpu_core_pct": (round((stats_after[1] - stats_before[1]) / elapsed * 100, 1)
                                                            if stats_before and stats_after else None),
                                    "checkpoint_mib": round(sum(p.stat().st_size for p in Path(directory).glob("*.json.gz"))
                                                            / 1024**2, 2)})
                return results
        finally:
            for ws in sockets:
                await ws.close()
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == "__main__":
    print(json.dumps({"samples": asyncio.run(run())}, indent=2))
