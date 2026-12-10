export const CONCEPTS = {
  sinr_db: ['SINR', 'How clearly a device hears its cell compared with interference and noise.', 'A low SINR can limit data even when the signal looks strong. It is one reading, not a diagnosis.'],
  received_power_dbm: ['Received power', 'How much of the serving cell’s signal reaches the device.', 'Strong received power does not rule out interference or congestion. More negative dBm means weaker power.'],
  interference_dbm: ['Interference', 'Unwanted radio energy that competes with the useful signal.', 'Compare it with received power and SINR before changing radio settings.'],
  prb_utilization_pct: ['Resource use', 'The share of the cell’s available radio resources currently occupied.', 'High use alongside many users supports congestion; it does not prove the cause alone.'],
  connected_users: ['Connected users', 'Devices currently attached to this virtual sector.', 'More users can raise demand, but their traffic volume also matters.'],
  throughput_mbps: ['Throughput', 'How much useful data the connection delivers each second.', 'Low throughput can come from radio quality, cell load, or a later network bottleneck.'],
  congestion: ['Congestion', 'Demand is using much of the available radio capacity.', 'Check resource use and users before reducing demand or moving users.'],
  handover: ['Handover', 'A device switches to a neighboring serving cell.', 'Forced offload can help a busy cell but may worsen the neighbor or radio quality.'],
  evidence_cost: ['Evidence cost', 'A modeled budget charged for each requested reading.', 'A useful reading may be worth its cost; an unnecessary reading consumes budget and simulated time.'],
  diagnostic_uncertainty: ['Diagnostic uncertainty', 'The model has several plausible causes or lacks support for this combination of readings.', 'These scores are uncalibrated synthetic-model outputs, not validated field probabilities.'],
  abstention: ['Abstention', 'Escalating because the evidence does not justify a diagnosis.', 'Escalation is an honest outcome when a risky intervention would be guesswork.'],
};

export function missionMood(mission, freshEvidence = false) {
  if (!mission) return 'neutral';
  if (mission.status === 'resolved') return 'relieved';
  if (mission.status === 'intervention_failed') return 'stressed';
  if (mission.status === 'escalated' || mission.status === 'abandoned') return 'concerned';
  if (freshEvidence) return 'surprised';
  if (mission.status === 'awaiting_measurement' || mission.status === 'diagnosed') return 'focused';
  return 'concerned';
}

export function missionObjective(mission) {
  if (!mission) return 'Choose one incident to investigate.';
  if (!mission.inspected) return `Locate and inspect ${mission.site_id}, the affected virtual site.`;
  if (mission.status === 'awaiting_measurement') return 'Wait for the requested reading; the simulation is advancing.';
  if (mission.status === 'ready_to_diagnose') return 'Compare the evidence, then diagnose or escalate.';
  if (mission.status === 'investigating' && mission.diagnostic_time_remaining_seconds <= 0)
    return 'The diagnostic window closed. Escalate rather than request unavailable evidence.';
  if (mission.status === 'investigating') return 'Choose the next reading. Each choice uses time and budget.';
  if (mission.status === 'diagnosed') return 'Choose a network change and judge it by the measured response.';
  if (mission.status === 'monitoring_recovery') return 'Watch five simulated readings before deciding whether service recovered.';
  if (mission.status === 'intervention_failed') return 'Roll back the failed setting before trying another response.';
  return 'Review the incident report and its measured outcome.';
}

export function featuredMeasurements(mission) {
  const options = mission?.measurement_options || [];
  const suggested = mission?.policy_recommendation?.measurement;
  return [...options].sort((a, b) => Number(b.required) - Number(a.required)
    || Number(a.id !== suggested) - Number(b.id !== suggested)
    || a.cost - b.cost).slice(0, 4);
}
