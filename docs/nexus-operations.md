# Nexus Operations

Nexus Operations adds a guided investigation layer to the existing metropolitan simulator. The network keeps running while a visitor accepts, minimizes, or completes a mission. Vinod is a fictional engineer; `web/assets/vinod.webp` is one original generated portrait, reused for every mission. The portrait prompt specified a realistic Indian senior network engineer in a navy shirt and safety vest, with telecom equipment in soft focus. No real engineer or carrier site is represented.

The panel synthesizes quiet electrical cues and a low equipment hum with the browser Web Audio API. Sound begins on a visitor's mission tap or explicit Sound control, can be muted, and stops when the panel is minimized or the tab is hidden. Vinod's dialogue is captioned; browser speech synthesis is disabled. A short two-tone cue signals an accepted incident. Audio is optional and mission progression never depends on it.

## Mission protocol

Three versioned missions use supported simulator faults and district-anchored hypothetical sites:

| Mission | District | Simulated cause | Recovery signal |
| --- | --- | --- | --- |
| The Silent Cell | Kharghar | Local congestion | PRB use falls by at least 20 percentage points |
| Rush Hour | Thane | Local congestion | PRB use falls by at least 20 percentage points |
| Invisible Interference | Vashi | Increased cochannel interference | Sector SINR rises by at least 2 dB |

Acceptance applies the mission fault at the sourced district anchor without resetting simulation time. The backend chooses the busiest sector at that hypothetical site. Site inspection, measurement request, evidence arrival, diagnosis, intervention, and recovery are validated state transitions. A diagnosis can be wrong; its correctness is disclosed only in a terminal report. Visitors may abstain and escalate. Restart resets mission evidence and reapplies the mission scenario in the same running session.

Mission measurements reuse the sequential hidden-evidence environment. Each reading has a cost and simulated arrival delay, with a 2.5-unit budget, 90-second freshness limit, and 120-second diagnostic window. The existing simulator-trained Gaussian model updates its hypotheses from arrived compatible evidence only. Its scores are **uncalibrated synthetic baseline outputs**, not field probabilities. Interference readings are displayed as evidence but excluded from that model because the baseline was not trained on them.

Visitors can request an optional Telco-AI measurement suggestion. It runs the existing expected-utility acquisition policy over current arrived evidence and feasible measurements; it never reads pending values or the mission's hidden fault label. The suggestion is advisory and does not spend budget or advance the mission.

Interventions call `set_parameter` on the actual simulator: traffic demand can be reduced to 0.25×, transmit power can be raised by 12 dB, a modeled 12 dB interference suppression can be applied, or 30% of users on the affected site can be forcibly reassociated to the nearest virtual tower. The offload is a risky modeled action; the simulator recalculates actual associations, SINR, load, and throughput. The other parameters act across the virtual network, so neighboring effects are part of the simulation. After five ticks, the backend compares the affected sector's measured mean against its preintervention value. An unsuccessful intervention can be rolled back. Applied settings are restored on mission abandonment, restart, or when a new mission starts, without resetting simulation time. The report retains intervention history, diagnosis, cost, elapsed simulated time, measured response, and ground truth after the outcome is terminal. No arbitrary game points or invented counterfactual values are reported.

## API and verification

`GET /v1/missions` lists public definitions. Session endpoints under `/v1/simulation/sessions/{session_id}/mission` accept a mission, inspect a site, request evidence, submit a diagnosis, apply or roll back an intervention, and obtain a terminal JSON report. Mission events use the existing ordered WebSocket stream. State is isolated per session and survives reconnects and page refresh through a tab-scoped session identifier while the backend session remains alive.

Run `python -m pytest -q` for state, budget, failure, recovery, API, and regression checks. The `experiments/operations_*.png` screenshots were captured from a browser exercising the full Kharghar path and mobile layout.

In one local 120-user, 30-tick check, the free simulation averaged 11.8 ms per tick and the guided mission averaged 9.6 ms per tick. This is a small run with normal timing noise; it supports only that mission processing did not dominate this check.

## Limits

The 3.5 GHz UMi model is a simplified research simulation. The current metropolitan building geometry outside the original South Mumbai obstruction sample is visual only. Demand mitigation and interference suppression are abstract controls, not physical RAN procedures. The generated character and every mission incident are fictional. The app records no human study results and makes no claim of field-calibrated recovery.

The map defaults to Esri World Imagery satellite tiles, with light OpenStreetMap streets available from the MAP selector. Both keep source credit visible on desktop and mobile. Metropolitan sessions start without an automatic fault; a mission applies its own fault when accepted. The affected site gains a pulsing red beacon that opens its inspection view.

The compact operations panel shows a 15-check investigation runbook tied to real mission state and evidence. Mission maps display pulsing coverage rings and two candidate neighbor links. Only the offload intervention changes associations; the other links are visual candidate routes. An unsuccessful five-reading recovery displays a red map overlay and keeps rollback available. Failed session actions retain enabled controls and offer a fresh run when the server session has expired.
