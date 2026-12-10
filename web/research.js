import {createPaths} from './paths.mjs';
import {runtimeConfig} from './runtime-config.mjs';
const paths=createPaths(runtimeConfig,location);
const $ = (selector) => document.querySelector(selector);
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const num = (x, digits = 2) => Number(x).toFixed(digits);
function table(parent, headings, rows) {
  const wrap = document.createElement('div'); wrap.className = 'table-wrap';
  const t = document.createElement('table'); t.className = 'research-table';
  const head = document.createElement('thead'), hr = document.createElement('tr');
  for (const title of headings) { const th = document.createElement('th'); th.textContent = title; hr.append(th); }
  head.append(hr); t.append(head); const body = document.createElement('tbody');
  for (const row of rows) { const tr = document.createElement('tr'); for (const value of row) { const td = document.createElement('td'); td.textContent = value; tr.append(td); } body.append(tr); }
  t.append(body); wrap.append(t); parent.replaceChildren(wrap);
}
async function get(path) { const response = await fetch(paths.apiPath(path)); if (!response.ok) throw Error(`${response.status} ${response.statusText}`); return response.json(); }
async function loadInventory() {
  try { const { results } = await get('/v1/experiments'); $('#results').replaceChildren(...results.map((item) => { const p = document.createElement('p'); p.textContent = `${item.name} · ${item.available ? 'available' : 'unavailable in this checkout'} · ${item.path}`; return p; })); }
  catch (error) { $('#results').textContent = `Experiment inventory unavailable: ${error.message}`; }
}
async function loadForecasts() {
  const rows = [];
  try {
    for (const technology of ['LTE', 'NR']) for (const horizon of ['15min', '30min', '60min', '120min']) {
      const result = await get(`/v1/forecasts/${technology}/${horizon}`);
      const best = Object.entries(result.models).sort((a, b) => a[1].mae_observation_weighted - b[1].mae_observation_weighted)[0];
      rows.push([technology, horizon, String(result.test_pairs), best[0], num(best[1].mae_observation_weighted), num(best[1].skill_vs_persistence * 100, 1) + '%']);
    }
    table($('#forecast-results'), ['Track', 'Horizon', 'Test pairs', 'Lowest-MAE model', 'MAE (pp)', 'Skill vs persistence'], rows);
  } catch (error) { $('#forecast-results').textContent = `Forecast results unavailable: ${error.message}`; }
}
async function loadDiagnostics() {
  try {
    const result = await get('/v1/experiment-artifacts/temporal-seed42'), known = result.known_faults, unknown = result.unknown_detection;
    table($('#diagnosis-results'), ['Test episodes', 'Exact match', 'Macro-F1', 'Micro-F1', 'Unknown rejection', 'Unknown acceptance'], [[String(known.test_episodes), pct(known.exact_match_accuracy), num(known.macro_f1), num(known.micro_f1), pct(unknown.rejection.unknown_rejection_rate), pct(unknown.rejection.unknown_acceptance_rate)]]);
    const note = document.createElement('p'); note.className = 'research-note'; note.textContent = `Unknown-family distance AUROC: ${num(unknown.metrics.mahalanobis_distance.auroc)}. The validation rule rejected only a small share of unknown examples; most unknown cases were still accepted.`; $('#diagnosis-results').append(note);
  } catch (error) { $('#diagnosis-results').textContent = `Diagnosis results unavailable: ${error.message}`; }
}
async function loadAcquisition() {
  try {
    const result = await get('/v1/experiment-artifacts/sequential-seed42'), policies = result.models.logistic_regression.policies;
    const names = [['initial_only', 'Initial evidence only'], ['delay_aware_loss_reduction', 'Delay-aware loss reduction'], ['complete_evidence_upper_bound', 'Complete evidence (idealized)']];
    table($('#acquisition-results'), ['Policy', 'Test episodes', 'Diagnostic loss', 'Coverage', 'Selective risk', 'Mean cost'], names.map(([key, label]) => { const p = policies[key]; return [label, String(p.test_episodes), num(p.mean_diagnostic_loss), pct(p.diagnostic_coverage), num(p.selective_risk), num(p.mean_measurement_cost)]; }));
  } catch (error) { $('#acquisition-results').textContent = `Acquisition results unavailable: ${error.message}`; }
}
loadInventory(); loadForecasts(); loadDiagnostics(); loadAcquisition();
