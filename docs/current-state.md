# Current state — 10 December 2026

The active branch is `codex/recover-project-environment`, based on recovery commit `da18fae`. Local Python 3.12 dependencies are in `.venv`; no legacy model stack or raw operational datasets are needed to run the site. The metropolitan map remains a geographically grounded, hypothetical RAN with 25 virtual sites and sourced district/land/building assets.

## Verified locally

- FastAPI serves the site, research page, assets, health API, session API, numerical RF tiles, and WebSocket stream. The scheduler now advances sessions without WebSocket subscribers until their 15-minute idle expiration.
- The browser showed satellite imagery, a distinct district RF overlay, Vinod's mission panel, and a complete Silent Cell flow: Kharghar site inspection, delayed SINR and PRB readings, congestion diagnosis, demand reduction, five recovery readings, resolved report, and return to exploration. The research page loaded. A follow-up browser check found that opacity 0.25 made the raster hard to see; at 0.55, both overview and district fields were visible while the city remained legible. Switching from SINR to resource use changed the displayed numerical field and legend. No console errors were observed. The default slider value is now 0.55. The browser screenshots were inspected but no separate artifact files were saved.
- Existing mission tests cover Silent Cell and Invisible Interference recovery, incorrect diagnosis, failed intervention and rollback, abstention, and event replay. A Rush Hour terminal recovery test was added. These are simulator outcomes, not field validation.
- `JsonSessionStore` provides versioned, compressed, atomic session checkpoints on a private local volume, including RNG state, user positions and demand, fault state, evidence queue, mission state, intervention history, and event sequence. A restart test verifies the exact next step and pending mission reading. It is wired when `TELCO_SESSION_STORE_DIR` is set. One backend worker is required.
- Frontend paths now come from `web/runtime-config.mjs` and `web/paths.mjs`; the deployed stage can set base path and API/WebSocket origins. HTTP polling uses actual server snapshots if WebSocket streaming drops. The status indicator distinguishes streaming, polling, stalled, and unavailable. Browser origins are allowlisted for WebSocket and CORS.
- Public RF requests are limited to 60 per session per 10 seconds, with two concurrent RF workers. Tiled requests accept at most 64×64 cells; the default whole-region grid is 64×64. A 128×128 metropolitan tile took about 0.85 seconds on this machine, so the browser no longer requests it. RF workers calculate from a frozen simulator copy, allowing the live scheduler to keep ticking.
- The sequential experiment test writes to a temporary directory, preserving tracked scientific outputs. Tests and deployment path checks are in `tests/`.

## Production boundary

The direct Vercel FastAPI host accepted WebSocket upgrades, but the portfolio cross-project rewrite returned HTTP 404 on upgrades. Process-local sessions and request-bound function lifetime prevent continuous, recoverable simulation in the current deployment. See `docs/deployment.md` for evidence and the recommended one-worker persistent backend. No production deployment or domain routing changed.

## Measured local sample

On this Windows environment, a 240-user metropolitan simulator averaged about 6.5 ms per tick over 30 ticks. An initial compressed checkpoint was about 154 KiB and took about 19 ms to write. These are single-session development measurements, not a public-load capacity estimate.
