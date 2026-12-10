# Development roadmap

1. **Release topology:** select and approve a persistent one-worker backend with a private durable volume. Configure `TELCO_SESSION_STORE_DIR`, allowed origins, and frontend runtime origins. Do not alter portfolio routing before a staging test.
2. **Staging verification:** test direct backend HTTP/WebSocket, automatic advancement with no subscriber, process restart restoration, HTTP fallback, and the portfolio page with the actual configured origins. Measure concurrent load and storage writes before setting public traffic limits.
3. **Browser evidence:** capture distributable screenshots at overview, district RF, each mission phase, and research page. Verify the subtle overview RF layer and inspect seams at adjacent tile boundaries in a desktop viewport.
4. **Research:** pursue a focused objective from `docs/research-status.md`, retaining dataset provenance and negative findings. Do not present synthetic outcomes as field validation.

The current implementation and production findings are summarized in `docs/current-state.md` and `docs/deployment.md`.
