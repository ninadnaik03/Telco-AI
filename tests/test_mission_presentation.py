import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for browser-module checks")
def test_featured_mission_presentation_uses_real_options_and_state():
    script = """import {CONCEPTS, featuredMeasurements, missionMood, missionObjective} from './web/mission-presentation.mjs';
import assert from 'node:assert/strict';
const mission = {status:'investigating',inspected:true,site_id:'MMR-V23',
  policy_recommendation:{measurement:'throughput_mbps'},measurement_options:[
    {id:'throughput_mbps',required:false,cost:.4},
    {id:'prb_utilization_pct',required:true,cost:.25},
    {id:'sinr_db',required:true,cost:.35},
    {id:'connected_users',required:false,cost:.15},
    {id:'latency_ms',required:false,cost:.4}]};
assert.deepEqual(featuredMeasurements(mission).map(x=>x.id),
  ['prb_utilization_pct','sinr_db','throughput_mbps','connected_users']);
assert.equal(missionMood({...mission,status:'awaiting_measurement'}),'focused');
assert.equal(missionMood({...mission,status:'intervention_failed'}),'stressed');
assert.equal(missionMood({...mission,status:'resolved'}),'relieved');
assert.match(missionObjective(mission),/next reading/);
assert.match(missionObjective({...mission,diagnostic_time_remaining_seconds:0}),/closed/);
for(const key of ['sinr_db','received_power_dbm','interference_dbm','prb_utilization_pct',
  'throughput_mbps','congestion','handover','evidence_cost','diagnostic_uncertainty','abstention'])
  assert.equal(CONCEPTS[key].length,3);
"""
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
