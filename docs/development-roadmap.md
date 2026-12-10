# Development roadmap

1. **Release topology:** choose and approve a persistent one-worker backend with a private durable volume. The measured starting specification is 2 vCPU/2 GiB RAM, 1 GiB volume, one replica, and no sleep; Fly.io Mumbai and a lower-cost DigitalOcean Bangalore VPS are compared in `docs/deployment.md`. Configure `TELCO_SESSION_STORE_DIR`, allowed origins, and frontend runtime origins. Do not alter portfolio routing before a staging test.
2. **Staging verification:** build the Python 3.12 container, verify its non-root volume permissions, then test direct backend HTTPS/WSS, automatic advancement with no subscriber, process restart restoration, HTTP fallback, and the portfolio page with actual configured origins. Measure longer-running traffic and storage growth before setting a public concurrency limit.
3. **Browser evidence:** finish Rush Hour and Invisible Interference to real terminal outcomes; inspect incorrect diagnosis, failed intervention, rollback, abstention, refresh, disconnect, and backend restart in the UI. Save and inspect the requested desktop/mobile captures. Chrome accessibility capture failed during the local 3D walkthrough, so this is still open.
4. **Research:** pursue a focused objective from `docs/research-status.md`, retaining dataset provenance and negative findings. Do not present synthetic outcomes as field validation.

The current implementation and production findings are summarized in `docs/current-state.md` and `docs/deployment.md`.
