import {OperationsAudio} from './operations-audio.js';

const button = (label, action, secondary = false) => {
  const element = document.createElement('button');
  element.type = 'button';
  element.textContent = label;
  if (secondary) element.className = 'op-secondary';
  element.onclick = action;
  return element;
};

export function createOperations({ api, sessionId, navigate, selectSite, refreshMap }) {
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
  const voiceControl = panel.querySelector('#op-voice');
  const replayControl = panel.querySelector('#op-replay');
  const audio = new OperationsAudio();
  const prefersReduced = matchMedia('(prefers-reduced-motion: reduce)');
  let catalog = [], mission = null, activeText = '', timer = null, busy = false, manualMute = false,
    policyVisible = false;
  const base = `/v1/simulation/sessions/${sessionId}`;

  function syncAudio() {
    const active = audio.enabled && !panel.hidden && !document.hidden && mission
      && !['resolved', 'escalated', 'abandoned'].includes(mission.status);
    if (active) audio.startAmbient(); else audio.stopAmbient();
    soundControl.textContent = audio.enabled ? '♪ Sound on' : '♪ Sound off';
    soundControl.setAttribute('aria-pressed', String(audio.enabled));
    voiceControl.textContent = audio.voiceEnabled ? '◖ Voice on' : '◖ Voice off';
    voiceControl.setAttribute('aria-pressed', String(audio.voiceEnabled));
  }
  soundControl.onclick = async () => {
    if (audio.enabled) { manualMute = true; audio.mute(); }
    else { manualMute = false; await audio.enable(); }
    syncAudio();
  };
  voiceControl.onclick = () => { audio.setVoice(!audio.voiceEnabled, activeText); syncAudio(); };
  replayControl.onclick = () => { audio.setVoice(true, activeText); syncAudio(); };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) window.speechSynthesis?.cancel();
    syncAudio();
  });

  function say(text) {
    if (text === activeText) return;
    activeText = text;
    clearInterval(timer);
    dialogue.textContent = '';
    if (!panel.hidden) audio.speak(text);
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
    if (opening && !portrait.src) portrait.src = '/assets/vinod.webp';
    if (opening && !manualMute) {
      if (audio.enabled) audio.cue('activate');
      else audio.enable().then(syncAudio);
    }
    if (panel.hidden) window.speechSynthesis?.cancel();
    syncAudio();
  };
  panel.querySelector('#op-close').onclick = () => {
    panel.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    window.speechSynthesis?.cancel();
    syncAudio();
  };

  async function mutate(path, payload) {
    if (busy) return;
    busy = true;
    if (!path.includes('/accept')) audio.cue('tap');
    actions.querySelectorAll('button').forEach(item => item.disabled = true);
    try {
      mission = await api(base + path, { method: 'POST', body: JSON.stringify(payload || {}) });
      if (path.includes('/accept')) policyVisible = false;
      reportBox.hidden = true;
      render();
      syncAudio();
      return mission;
    } catch (error) {
      say(error.message.replace(/^.*"detail":"?/, '').replace(/"?}\s*$/, ''));
    } finally { busy = false; }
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
      row.textContent = `${name.replaceAll('_', ' ')}  ${Number(value).toFixed(1)}`;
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
  }

  function render() {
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
    const stages = ['investigating', 'awaiting_measurement', 'ready_to_diagnose',
      'diagnosed', 'monitoring_recovery', 'resolved'];
    progress.textContent = `${Math.max(1, stages.indexOf(mission.status) + 1)} / 6`;
    say(mission.dialogue);
    renderEvidence();
    const state = mission.status;
    if (state === 'investigating' || state === 'ready_to_diagnose') {
      if (!mission.inspected) {
        actions.append(button('Inspect affected site', () => selectSite(mission.site_id)));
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
      if (state === 'ready_to_diagnose') {
        const select = choice(['congestion', 'increased_interference', 'coverage_degradation',
          'transport_bottleneck', 'compute_reduction'].map(value => ({ value,
          label: value.replaceAll('_', ' ') })), 'op-diagnosis-choice');
        actions.append(button('Submit diagnosis', () => mutate('/mission/diagnosis',
          { hypothesis: select.value })));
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
        if (fresh?.location) navigate(fresh.location);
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
  async function onEvent(event) {
    if (event.mission_id && audio.enabled) {
      if (event.event_type === 'MeasurementArrived') audio.cue('received');
      if (event.event_type === 'InterventionApplied') audio.cue('applied');
      if (event.event_type === 'RecoveryObserved') audio.cue(event.recovered ? 'success' : 'failed');
    }
    if (event.event_type === 'Snapshot' || event.event_type === 'SessionReset') {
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
    await action('inspect', { entity_id: entityId });
  }
  return { init, onEvent, inspect, get mission() { return mission; } };
}
