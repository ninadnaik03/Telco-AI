import {OperationsAudio} from './operations-audio.js';

const RUNBOOK = [
  'Dispatch incident', 'Locate affected district', 'Confirm virtual site',
  'Inspect tower and sector', 'Review network load', 'Choose first reading',
  'Receive first reading', 'Choose second reading', 'Receive second reading',
  'Compare all required evidence', 'Submit likely cause', 'Choose network response',
  'Apply simulated change', 'Verify measured recovery', 'Review incident report',
];
const METRICS = {
  sinr_db: ['SINR', 'dB · signal clarity'],
  prb_utilization_pct: ['Radio resource use', '% · cell load'],
  connected_users: ['Connected users', 'users · demand'],
  received_power_dbm: ['Received power', 'dBm · signal strength'],
  interference_dbm: ['Interference', 'dBm · unwanted radio energy'],
  throughput_mbps: ['Throughput', 'Mbps · delivered data'],
  latency_ms: ['Latency', 'ms · response delay'],
  bler_pct: ['Block errors', '% · failed radio blocks'],
};

function checkpoint(mission, mapAcknowledged, reviewedReadings, comparedEvidence) {
  if (!mission) return 0;
  const count = Object.keys(mission.evidence || {}).length;
  if (['resolved', 'escalated', 'abandoned'].includes(mission.status)) return 15;
  if (mission.status === 'intervention_failed') return 14;
  if (mission.status === 'monitoring_recovery') return 13;
  if (mission.status === 'diagnosed') return 12;
  if (mission.status === 'ready_to_diagnose') return comparedEvidence ? 11 : 10;
  if (mission.status === 'awaiting_measurement') return count ? 8 : 6;
  if (count >= 2) return 9;
  if (count) return reviewedReadings ? 7 : 6;
  return mission.inspected ? 5 : mapAcknowledged ? 3 : 1;
}

const button = (label, action, secondary = false) => {
  const element = document.createElement('button');
  element.type = 'button';
  element.textContent = label;
  if (secondary) element.className = 'op-secondary';
  element.onclick = action;
  return element;
};

export function createOperations({ api, assetPath, sessionId, navigate, selectSite, refreshMap, onMissionChange }) {
  const panel = document.querySelector('#mission-panel');
  const toggle = document.querySelector('#operations-toggle');
  const actions = panel.querySelector('#op-actions');
  const dialogue = panel.querySelector('#op-dialogue');
  const evidence = panel.querySelector('#op-evidence');
  const heading = panel.querySelector('#op-heading');
  const progress = panel.querySelector('#op-progress');
  const portrait = panel.querySelector('#op-portrait');
  const reportBox = panel.querySelector('#op-report');
  const skip = panel.querySelector('#op-skip');
  const soundControl = panel.querySelector('#op-sound');
  const runbook = panel.querySelector('#op-runbook');
  const errorBox = panel.querySelector('#op-error');
  const outcome = document.querySelector('#mission-outcome');
  const audio = new OperationsAudio();
  const prefersReduced = matchMedia('(prefers-reduced-motion: reduce)');
  let catalog = [], mission = null, activeText = '', timer = null, busy = false, manualMute = false,
    policyVisible = false;
  let mapAcknowledged = false, reviewedReadings = 0, comparedEvidence = false;
  let lastOutcome = '';
  const base = `/v1/simulation/sessions/${sessionId}`;

  function syncAudio() {
    const active = audio.enabled && !panel.hidden && !document.hidden && mission
      && !['resolved', 'escalated', 'abandoned'].includes(mission.status);
    if (active) audio.startAmbient(); else audio.stopAmbient();
    soundControl.textContent = audio.enabled ? '♪ Sound on' : '♪ Sound off';
    soundControl.setAttribute('aria-pressed', String(audio.enabled));
  }
  soundControl.onclick = async () => {
    if (audio.enabled) { manualMute = true; audio.mute(); }
    else { manualMute = false; await audio.enable(); }
    syncAudio();
  };
  document.addEventListener('visibilitychange', syncAudio);

  function say(text) {
    if (text === activeText) return;
    activeText = text;
    clearInterval(timer);
    dialogue.textContent = '';
    if (prefersReduced.matches) { dialogue.textContent = text; return; }
    let position = 0;
    timer = setInterval(() => {
      position = Math.min(text.length, position + 6);
      dialogue.textContent = text.slice(0, position);
      if (position === text.length) clearInterval(timer);
    }, 22);
  }
  skip.onclick = () => { clearInterval(timer); dialogue.textContent = activeText; };
  toggle.onclick = () => {
    const opening = panel.hidden;
    panel.hidden = !panel.hidden;
    toggle.setAttribute('aria-expanded', String(!panel.hidden));
    if (opening && !portrait.src) portrait.src = assetPath('/assets/vinod.webp');
    if (opening && !manualMute) {
      if (audio.enabled) audio.cue('activate');
      else audio.enable().then(syncAudio);
    }
    syncAudio();
  };
  panel.querySelector('#op-close').onclick = () => {
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    syncAudio();
  };
  outcome.querySelector('#outcome-dismiss').onclick = () => {
    outcome.hidden = true;
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    if (mission?.status === 'resolved') showReport();
  };

  async function mutate(path, payload) {
    if (busy) return;
    busy = true;
    if (!path.includes('/accept')) audio.cue('tap');
    actions.querySelectorAll('button').forEach(item => item.disabled = true);
    try {
      let result;
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          result = await api(base + path, { method: 'POST', body: JSON.stringify(payload || {}) });
          break;
        } catch (error) {
          if (error.status !== 404 || attempt === 2) throw error;
          await new Promise(resolve => setTimeout(resolve, 250 * (attempt + 1)));
        }
      }
      mission = result;
      if (path.includes('/accept')) {
        policyVisible = false;
        mapAcknowledged = false;
        reviewedReadings = 0;
        comparedEvidence = false;
        audio.cue('alert');
      }
      errorBox.hidden = true;
      reportBox.hidden = true;
      render();
      syncAudio();
      return mission;
    } catch (error) {
      errorBox.replaceChildren();
      const message = document.createElement('p');
      message.textContent = error.status === 404
        ? 'This simulation session is no longer available. Start a fresh run to continue.'
        : `Action could not finish: ${error.message}`;
      errorBox.append(message);
      errorBox.append(button(error.status === 404 ? 'Start fresh run' : 'Retry action', () => {
        if (error.status === 404) {
          try { sessionStorage.removeItem('nexus-operations-session'); } catch (_) { /* storage disabled */ }
          location.reload();
        } else mutate(path, payload);
      }));
      errorBox.hidden = false;
      audio.cue('failed');
    } finally {
      busy = false;
      actions.querySelectorAll('button').forEach(item => item.disabled = false);
    }
  }
  const action = (name, fields = {}) => mutate('/mission/actions', { action: name, ...fields });

  function choice(items, id) {
    const select = document.createElement('select');
    select.id = id;
    select.setAttribute('aria-label', id.replace('op-', '').replace('-', ' '));
    for (const item of items) {
      const option = document.createElement('option');
      option.value = item.value;
      option.textContent = item.label;
      select.append(option);
    }
    actions.append(select);
    return select;
  }
  function renderEvidence() {
    evidence.replaceChildren();
    if (!mission) return;
    for (const [name, value] of Object.entries(mission.evidence || {})) {
      const row = document.createElement('div');
      const [label, unit] = METRICS[name] || [name.replaceAll('_', ' '), ''];
      row.textContent = `${label}: ${Number(value).toFixed(1)} ${unit}`;
      evidence.append(row);
    }
    if (mission.model?.fault_probabilities) {
      const top = Object.entries(mission.model.fault_probabilities)
        .sort((a, b) => b[1] - a[1]).slice(0, 2);
      const model = document.createElement('small');
      model.textContent = mission.model.is_supported === false
        ? 'TELCO-AI · outside validation support; abstention is appropriate'
        : `TELCO-AI · ${top.map(([name, value]) => `${name.replaceAll('_', ' ')} ${(value * 100).toFixed(0)}%`).join(' · ')} · uncalibrated`;
      evidence.append(model);
    }
    if (policyVisible && mission.policy_recommendation) {
      const suggestion = document.createElement('small');
      const item = mission.policy_recommendation;
      suggestion.textContent = item.measurement
        ? `AI policy suggests ${item.measurement.replaceAll('_', ' ')} (expected risk reduction ${item.expected_risk_reduction.toFixed(3)}). Synthetic model only.`
        : 'AI policy finds no positive-value reading on its synthetic baseline. Mission evidence is still required for diagnosis.';
      evidence.append(suggestion);
    }
    const budget = document.createElement('small');
    budget.textContent = `Evidence cost ${mission.spent_budget.toFixed(2)} / 2.50 units`;
    evidence.append(budget);
    if (mission.offloaded_users) {
      const route = document.createElement('small');
      route.textContent = `${mission.offloaded_users} users rerouted to the nearest virtual tower. Signal quality may worsen.`;
      evidence.append(route);
    }
  }

  function render() {
    onMissionChange?.(mission);
    const step = checkpoint(mission, mapAcknowledged, reviewedReadings, comparedEvidence);
    progress.textContent = mission ? `${String(step).padStart(2, '0')} / 15` : `1 / ${catalog.length}`;
    const list = document.createElement('ol');
    RUNBOOK.forEach((label, index) => {
      const item = document.createElement('li');
      item.textContent = label;
      item.className = index < step ? 'complete' : index === step ? 'current' : '';
      list.append(item);
    });
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = mission ? `RUNBOOK ${step}/15 · ${RUNBOOK[Math.min(step, 14)]}` : '15-step investigation runbook';
    details.append(summary, list);
    details.open = runbook.querySelector('details')?.open || false;
    runbook.replaceChildren(details);
    const stateForOutcome = mission?.status;
    if (stateForOutcome !== lastOutcome) {
      lastOutcome = stateForOutcome || '';
      if (stateForOutcome === 'intervention_failed' || stateForOutcome === 'resolved') {
        outcome.className = stateForOutcome === 'resolved' ? 'success' : 'failure';
        outcome.querySelector('#outcome-kicker').textContent = stateForOutcome === 'resolved' ? 'RECOVERY CONFIRMED' : 'RECOVERY TARGET MISSED';
        outcome.querySelector('#outcome-title').textContent = stateForOutcome === 'resolved' ? 'Service improved' : 'Intervention failed';
        outcome.querySelector('#outcome-detail').textContent = stateForOutcome === 'resolved'
          ? 'Five simulated readings met the recovery criterion. Review the incident report.'
          : 'Five simulated readings did not meet the recovery criterion. Roll back and choose another response.';
        outcome.querySelector('#outcome-dismiss').textContent = stateForOutcome === 'resolved'
          ? 'View incident report' : 'Return to controls';
        outcome.hidden = false;
        if (audio.enabled) audio.cue(stateForOutcome === 'resolved' ? 'success' : 'failed');
      } else outcome.hidden = true;
    }
    actions.replaceChildren();
    if (!mission) {
      syncAudio();
      const first = catalog[0];
      heading.textContent = 'MISSION AVAILABLE';
      progress.textContent = `1 / ${catalog.length}`;
      say(first?.id === 'silent-cell'
        ? "Something's wrong near Kharghar. Let's inspect the affected virtual sector."
        : 'Choose an operations investigation.');
      evidence.replaceChildren();
      if (catalog.length) {
        const select = choice(catalog.map(item => ({ value: item.id,
          label: `${item.title} · ${item.district}` })), 'op-mission-choice');
        actions.append(button('Start investigation', async () => {
          if (!manualMute) {
            if (!audio.enabled) await audio.enable(); else audio.cue('activate');
          }
          const accepted = await mutate(`/missions/${select.value}/accept`);
          if (accepted?.location) { navigate(accepted.location); refreshMap(); }
        }));
      }
      actions.append(button('Explore freely', () => { panel.hidden = true; syncAudio(); }, true));
      return;
    }
    syncAudio();
    heading.textContent = mission.definition.title.toUpperCase();
    say(mission.dialogue);
    renderEvidence();
    const state = mission.status;
    if (state === 'investigating' || state === 'ready_to_diagnose') {
      if (!mission.inspected) {
        if (!mapAcknowledged) actions.append(button('Locate incident on map', () => {
          mapAcknowledged = true;
          navigate(mission.location);
          audio.cue('tap');
          render();
        }));
        else actions.append(button('Inspect affected site', () => selectSite(mission.site_id)));
      } else if (Object.keys(mission.evidence || {}).length > reviewedReadings) {
        actions.append(button('Review new reading', () => {
          reviewedReadings = Object.keys(mission.evidence || {}).length;
          audio.cue('received');
          render();
        }));
      } else {
        actions.append(button('Ask Telco-AI for a reading', () => {
          policyVisible = true;
          audio.cue('tap');
          renderEvidence();
        }, true));
        const choices = mission.available_measurements.map(name => ({ value: name,
          label: `Request ${name.replaceAll('_', ' ')}` }));
        if (choices.length) {
          const select = choice(choices, 'op-measurement-choice');
          actions.append(button('Request reading', () => action('request', { measurement_id: select.value })));
        }
      }
      if (state === 'ready_to_diagnose' && mission.inspected
          && Object.keys(mission.evidence || {}).length <= reviewedReadings) {
        if (!comparedEvidence) actions.append(button('Compare evidence before diagnosis', () => {
          comparedEvidence = true;
          policyVisible = true;
          render();
        }));
        else {
          const select = choice(['congestion', 'increased_interference', 'coverage_degradation',
            'transport_bottleneck', 'compute_reduction'].map(value => ({ value,
            label: value.replaceAll('_', ' ') })), 'op-diagnosis-choice');
          actions.append(button('Submit diagnosis', () => mutate('/mission/diagnosis',
            { hypothesis: select.value })));
        }
      }
      actions.append(button('Escalate: insufficient evidence', () => mutate('/mission/diagnosis',
        { hypothesis: 'insufficient_evidence' }), true));
    } else if (state === 'awaiting_measurement') {
      const note = document.createElement('span');
      note.textContent = `Awaiting ${mission.pending_measurements.join(', ')} · simulation continues`;
      actions.append(note);
    } else if (state === 'diagnosed') {
      const select = choice(mission.interventions.map(item => ({ value: item.id,
        label: item.label })), 'op-intervention-choice');
      actions.append(button('Apply intervention', async () => {
        const changed = await mutate('/mission/intervention', { intervention_id: select.value });
        if (changed) refreshMap();
      }));
    } else if (state === 'monitoring_recovery') {
      const note = document.createElement('span');
      note.textContent = `Monitoring ${mission.recovery_samples} / ${mission.recovery_required} readings`;
      actions.append(note);
    } else if (state === 'intervention_failed') {
      actions.append(button('Roll back setting', () => action('rollback')));
    } else if (['resolved', 'escalated', 'abandoned'].includes(state)) {
      actions.append(button('View incident report', showReport));
      actions.append(button('Restart mission', async () => {
        const fresh = await action('restart');
        if (fresh?.location) {
          mapAcknowledged = false;
          reviewedReadings = 0;
          comparedEvidence = false;
          navigate(fresh.location);
        }
      }, true));
      actions.append(button('Free exploration', () => { panel.hidden = true; syncAudio(); }, true));
    }
    if (!['resolved', 'escalated', 'abandoned'].includes(state)) {
      actions.append(button('Leave investigation', () => action('abandon'), true));
    }
  }

  async function showReport() {
    try {
      const report = await api(`${base}/mission/report`);
      reportBox.replaceChildren();
      reportBox.hidden = false;
      const lines = [
        `Outcome: ${report.status}`,
        `Simulated cause: ${report.simulated_ground_truth.replaceAll('_', ' ')}`,
        `Your diagnosis: ${(report.visitor_diagnosis || 'none').replaceAll('_', ' ')}`,
        `Site: ${report.site_id} · ${report.mission.district}`,
        `Evidence cost: ${report.measurement_cost_units.toFixed(2)} units`,
        `Elapsed: ${report.elapsed_simulation_seconds} simulated seconds`,
      ];
      if (report.intervention) lines.push(`Intervention: ${report.intervention.label}`);
      if (report.intervention?.observed_improvement !== undefined)
        lines.push(`Measured improvement: ${report.intervention.observed_improvement.toFixed(1)} ${report.recovery_criterion.metric}`);
      for (const line of lines) { const row = document.createElement('p'); row.textContent = line; reportBox.append(row); }
      reportBox.append(button('Export JSON', () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
        const link = document.createElement('a'); link.href = url;
        link.download = `${report.mission.id}-incident.json`; link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }, true));
    } catch (error) { say(error.message); }
  }

  async function init() {
    catalog = (await api('/v1/missions')).missions;
    try { mission = await api(`${base}/mission`); } catch (_) { mission = null; }
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    render();
  }
  function sessionLost() {
    panel.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    audio.stopAmbient();
    errorBox.replaceChildren();
    const message = document.createElement('p');
    message.textContent = 'The live simulation session ended. Start a fresh run to investigate again.';
    errorBox.append(message, button('Start fresh run', () => {
      try { sessionStorage.removeItem('nexus-operations-session'); } catch (_) { /* storage disabled */ }
      location.reload();
    }));
    errorBox.hidden = false;
  }
  async function onEvent(event) {
    if (event.mission_id && audio.enabled) {
      if (event.event_type === 'MeasurementArrived') audio.cue('received');
      if (event.event_type === 'InterventionApplied') audio.cue('applied');
      if (event.event_type === 'RecoveryObserved') audio.cue(event.recovered ? 'success' : 'failed');
    }
    if (event.event_type === 'Snapshot' || event.event_type === 'SessionReset') {
      if (event.snapshot?.mission || event.event_type === 'SessionReset')
        mission = event.snapshot?.mission || null;
      render();
      return;
    }
    if (!event.mission_id || !mission || event.mission_id !== mission.definition.id) return;
    try { mission = await api(`${base}/mission`); render(); } catch (_) { /* session may have expired */ }
  }
  async function inspect(entityId) {
    if (!mission || mission.inspected || !['investigating', 'ready_to_diagnose'].includes(mission.status)) return;
    if (entityId !== mission.site_id && entityId !== mission.sector_id) return;
    mapAcknowledged = true;
    await action('inspect', { entity_id: entityId });
  }
  return { init, onEvent, inspect, sessionLost, get mission() { return mission; } };
}
