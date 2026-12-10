"""The same frontend path rules must work locally and behind the portfolio prefix."""
import json
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for browser-module checks")
def test_runtime_paths_do_not_duplicate_prefix_or_use_wrong_socket_host():
    script = """
import {createPaths} from './web/paths.mjs';
const local = createPaths({basePath:'', webSocketOrigin:''}, {protocol:'http:', host:'127.0.0.1:8000'});
const production = createPaths({basePath:'/telco-ai', webSocketOrigin:'https://telco-ai-nexus.vercel.app'},
  {protocol:'https:', host:'ninadnaik.dev'});
const split = createPaths({basePath:'/telco-ai', apiOrigin:'https://api.example.com',
  webSocketOrigin:'https://api.example.com'}, {protocol:'https:', host:'ninadnaik.dev'});
console.log(JSON.stringify({
  localApi:local.apiPath('/v1/health'),
  localSocket:local.streamUrl('/v1/simulation/sessions/x/stream', 3),
  api:production.apiPath('/v1/health'),
  alreadyPrefixed:production.apiPath('/telco-ai/v1/health'),
  asset:production.assetPath('/assets/vinod.webp'),
  socket:production.streamUrl('/v1/simulation/sessions/x/stream', 3),
  restoredSocket:production.streamUrl('/telco-ai/v1/simulation/sessions/x/stream', 3),
  splitApi:split.apiPath('/telco-ai/v1/health'),
  splitSocket:split.streamUrl('/v1/simulation/sessions/x/stream', 3)
}));
"""
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "localApi": "/v1/health",
        "localSocket": "ws://127.0.0.1:8000/v1/simulation/sessions/x/stream?after_sequence=3",
        "api": "/telco-ai/v1/health",
        "alreadyPrefixed": "/telco-ai/v1/health",
        "asset": "/telco-ai/assets/vinod.webp",
        "socket": "wss://telco-ai-nexus.vercel.app/v1/simulation/sessions/x/stream?after_sequence=3",
        "restoredSocket": "wss://telco-ai-nexus.vercel.app/v1/simulation/sessions/x/stream?after_sequence=3",
        "splitApi": "https://api.example.com/v1/health",
        "splitSocket": "wss://api.example.com/v1/simulation/sessions/x/stream?after_sequence=3",
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for browser-module checks")
def test_resync_snapshot_can_reset_a_cursor_after_server_checkpoint_recovery():
    script = """
import {nextSequence} from './web/stream-sequence.mjs';
console.log(JSON.stringify([
  nextSequence(10,{event_type:'StateDelta',sequence:9}),
  nextSequence(10,{event_type:'Snapshot',resync:true,sequence:9}),
  nextSequence(9,{event_type:'StateDelta',sequence:10})
]));
"""
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [None, 9, 10]
