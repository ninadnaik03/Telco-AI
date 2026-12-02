const $ = (s) => document.querySelector(s);
let session, viewer, ws, sequence = 0, paused = false, heatEntities = [];
const eventList = $('#events');
function log(type, detail = '') { const row = document.createElement('li'); row.textContent = `${new Date().toLocaleTimeString()} · ${type}${detail ? ` · ${detail}` : ''}`; eventList.prepend(row); while (eventList.children.length > 50) eventList.lastChild.remove(); }
async function api(url, options = {}) { const response = await fetch(url, { headers: { 'content-type': 'application/json' }, ...options }); if (!response.ok) throw Error(await response.text()); return response.json(); }
function draw(snapshot) {
  if (!snapshot || !viewer) return;
  viewer.entities.removeAll(); heatEntities = [];
  for (const site of snapshot.base_stations || []) viewer.entities.add({ id: site.id, position: Cesium.Cartesian3.fromDegrees(site.longitude, site.latitude, site.height_m), point: { pixelSize: 11, color: Cesium.Color.fromCssColorString('#c5f36b'), outlineColor: Cesium.Color.BLACK, outlineWidth: 2 }, label: { text: site.id, font: '11px monospace', fillColor: Cesium.Color.WHITE, showBackground: true } });
  for (const cell of snapshot.sectors || []) viewer.entities.add({ id: cell.id, position: Cesium.Cartesian3.fromDegrees(cell.longitude, cell.latitude), point: { pixelSize: 5, color: Cesium.Color.CYAN }, description: `${cell.id}<br>PRB ${cell.prb_utilization_pct.toFixed(1)}%` });
  for (const user of snapshot.users || []) viewer.entities.add({ id: user.id, position: Cesium.Cartesian3.fromDegrees(user.longitude, user.latitude), point: { pixelSize: 4, color: Cesium.Color.WHITE.withAlpha(.8) }, description: `${user.id}<br>${user.associated_sector_id}` });
  $('#users').textContent = snapshot.summary.connected_users; $('#prb').textContent = `${snapshot.summary.mean_prb_utilization_pct.toFixed(1)}%`; $('#sinr').textContent = `${snapshot.summary.mean_sinr_db.toFixed(1)} dB`; $('#clock').textContent = `T+${String(Math.floor(snapshot.simulation_time_seconds)).padStart(3, '0')}s`;
}
async function paintHeatmap() {
  if (!session || !viewer) return;
  for (const entity of heatEntities) viewer.entities.remove(entity); heatEntities = [];
  const data = await api(`/v1/simulation/sessions/${session.session_id}/heatmap/${$('#metric').value}`), bounds = data.bounds;
  for (let row = 0; row < data.rows; row++) for (let col = 0; col < data.columns; col++) {
    const value = data.values[row * data.columns + col], fraction = (value - data.minimum) / (data.maximum - data.minimum || 1);
    const west = bounds.west + (bounds.east - bounds.west) * Math.max(0, col - .5) / (data.columns - 1), east = bounds.west + (bounds.east - bounds.west) * Math.min(data.columns - 1, col + .5) / (data.columns - 1);
    const south = bounds.south + (bounds.north - bounds.south) * Math.max(0, row - .5) / (data.rows - 1), north = bounds.south + (bounds.north - bounds.south) * Math.min(data.rows - 1, row + .5) / (data.rows - 1);
    heatEntities.push(viewer.entities.add({ rectangle: { coordinates: Cesium.Rectangle.fromDegrees(west, south, east, north), material: Cesium.Color.fromHsl(.02 + .34 * fraction, .8, .52, .32) } }));
  }
}
function connect() {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws'; ws = new WebSocket(`${scheme}://${location.host}${session.stream_url}?after_sequence=${sequence}`);
  ws.onopen = () => { $('#connection').textContent = '● LIVE'; $('#connection').style.color = '#c5f36b'; };
  ws.onclose = () => { $('#connection').textContent = '● Reconnecting'; setTimeout(connect, 1000); };
  ws.onmessage = async (message) => { const event = JSON.parse(message.data); sequence = event.sequence || sequence;
    if (event.event_type === 'Snapshot') { draw(event.snapshot); await paintHeatmap(); }
    if (event.event_type === 'StateDelta') { try { draw(await api(`/v1/simulation/sessions/${session.session_id}`)); await paintHeatmap(); } catch { /* reconnect will provide a full snapshot */ } }
    if (['AnomalyDetected', 'MeasurementRequested', 'MeasurementArrived', 'BeliefUpdated', 'DiagnosisAccepted', 'DiagnosisAbstained', 'FaultInjected', 'SessionReset'].includes(event.event_type)) { log(event.event_type, event.measurement_id || event.sector_id || event.source || ''); if (event.event_type === 'SessionReset') { draw(event.snapshot); await paintHeatmap(); } }
  };
}
function initMap() {
  if (!window.Cesium) { $('#map-status').textContent = '3D map unavailable: CesiumJS could not load.'; return; }
  viewer = new Cesium.Viewer('cesiumContainer', { animation: false, timeline: false, baseLayerPicker: false, geocoder: false, sceneModePicker: false, navigationHelpButton: false, terrainProvider: new Cesium.EllipsoidTerrainProvider() });
  viewer.imageryLayers.removeAll(); viewer.imageryLayers.addImageryProvider(new Cesium.OpenStreetMapImageryProvider({ url: 'https://tile.openstreetmap.org/', credit: '© OpenStreetMap contributors' }));
  viewer.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(72.826, 18.926, 5600), orientation: { pitch: Cesium.Math.toRadians(-68), heading: 0, roll: 0 } }); $('#map-status').remove();
  Cesium.GeoJsonDataSource.load('/assets/mumbai_buildings.geojson', { clampToGround: false, stroke: Cesium.Color.fromCssColorString('#7a8e9b'), fill: Cesium.Color.fromCssColorString('#596a77').withAlpha(.72), strokeWidth: 1 }).then((buildings) => {
    for (const entity of buildings.entities.values) if (entity.polygon) {
      const raw = entity.properties?.height_m?.getValue(Cesium.JulianDate.now()) ?? 9;
      entity.polygon.height = 0; entity.polygon.extrudedHeight = Number(raw);
      entity.polygon.material = Cesium.Color.fromCssColorString('#657985').withAlpha(.72);
      entity.polygon.outline = true; entity.polygon.outlineColor = Cesium.Color.fromCssColorString('#9aabb4');
    }
    viewer.dataSources.add(buildings); log('OSM buildings loaded', `${buildings.entities.values.length} footprints; tagged and estimated heights labeled in asset metadata`);
  }).catch((error) => log('Building layer unavailable', error.message));
}
async function start() { initMap(); try { session = await api('/v1/simulation/sessions', { method: 'POST', body: JSON.stringify({ seed: 42, users: 60 }) }); draw(session.snapshot); await paintHeatmap(); connect(); log('Session created', 'hypothetical virtual RAN; uncalibrated simulator diagnosis'); } catch (error) { $('#connection').textContent = '● API unavailable'; log('Unable to start', error.message); } }
$('#metric').onchange = () => paintHeatmap().catch((error) => log('Heatmap error', error.message));
$('#pause').onclick = () => { paused = !paused; ws?.send(JSON.stringify({ command: paused ? 'pause' : 'resume' })); $('#pause').textContent = paused ? 'Resume' : 'Pause'; };
$('#speed').onchange = () => ws?.send(JSON.stringify({ command: 'set_speed', speed: Number($('#speed').value) }));
$('#fault').onchange = () => { const fault = $('#fault').value; if (fault) ws?.send(JSON.stringify({ command: 'inject_fault', fault })); $('#fault').value = ''; };
$('#reset').onclick = () => ws?.send(JSON.stringify({ command: 'reset', seed: 42 })); $('#clear').onclick = () => eventList.replaceChildren(); start();
