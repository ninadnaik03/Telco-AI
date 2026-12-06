/** Visual links are candidate neighboring sites, not a claimed live handover. */
export function createMissionEffects(viewer, getSites) {
  const Cesium = window.Cesium;
  let entities = [];
  let key = '';
  const add = definition => {
    const entity = viewer.entities.add(definition);
    entities.push(entity);
    return entity;
  };
  const clear = () => {
    for (const entity of entities) viewer.entities.remove(entity);
    entities = [];
    key = '';
  };
  function show(mission) {
    if (!mission?.location || ['resolved', 'escalated', 'abandoned'].includes(mission.status)) {
      clear();
      return;
    }
    const nextKey = `${mission.definition.id}:${mission.site_id}:${mission.status}:${mission.intervention?.id || ''}`;
    if (key === nextKey) return;
    clear();
    key = nextKey;
    const { longitude: lon, latitude: lat } = mission.location;
    const origin = Cesium.Cartesian3.fromDegrees(lon, lat, 36);
    const red = Cesium.Color.fromCssColorString('#f3454e');
    const cyan = Cesium.Color.fromCssColorString('#54e1e5');
    add({ id: 'mission-tower-glow', position: origin,
      point: { pixelSize: 18, color: red, outlineColor: Cesium.Color.WHITE, outlineWidth: 3,
        disableDepthTestDistance: Number.POSITIVE_INFINITY },
      label: { text: `${mission.site_id} · INCIDENT`, font: 'bold 14px sans-serif',
        showBackground: true, backgroundColor: Cesium.Color.fromCssColorString('#151b25').withAlpha(.9),
        fillColor: Cesium.Color.WHITE, pixelOffset: new Cesium.Cartesian2(0, -30),
        disableDepthTestDistance: Number.POSITIVE_INFINITY } });
    for (let index = 0; index < 3; index++) {
      add({ id: `mission-effect-ring-${index}`, position: Cesium.Cartesian3.fromDegrees(lon, lat, 2),
        ellipse: { semiMajorAxis: new Cesium.CallbackProperty(() => 75 + ((Date.now() / 2200 + index / 3) % 1) * 620, false),
          semiMinorAxis: new Cesium.CallbackProperty(() => 75 + ((Date.now() / 2200 + index / 3) % 1) * 620, false),
          material: new Cesium.ColorMaterialProperty(new Cesium.CallbackProperty(() =>
            red.withAlpha(.12 * (1 - ((Date.now() / 2200 + index / 3) % 1))), false)),
          outline: true, outlineColor: red.withAlpha(.6) } });
    }
    const neighbors = (getSites() || []).filter(site => site.id !== mission.site_id)
      .sort((a, b) => Math.hypot(a.longitude - lon, a.latitude - lat) - Math.hypot(b.longitude - lon, b.latitude - lat))
      .slice(0, 2);
    for (const [index, site] of neighbors.entries()) {
      const activeRoute = index === 0 && mission.intervention?.id === 'offload_neighbors';
      const linkColor = activeRoute ? Cesium.Color.fromCssColorString('#5cf2a9') : cyan;
      const destination = Cesium.Cartesian3.fromDegrees(site.longitude, site.latitude, 36);
      add({ id: `mission-neighbor-${site.id}`, position: destination,
        point: { pixelSize: activeRoute ? 16 : 12, color: linkColor, outlineColor: Cesium.Color.WHITE, outlineWidth: 2,
          disableDepthTestDistance: Number.POSITIVE_INFINITY },
        label: { text: `${site.id} · ${activeRoute ? 'OFFLOAD ROUTE' : 'NEIGHBOR CANDIDATE'}`, font: 'bold 11px sans-serif', showBackground: true,
          backgroundColor: Cesium.Color.fromCssColorString('#151b25').withAlpha(.86),
          pixelOffset: new Cesium.Cartesian2(0, -25),
          disableDepthTestDistance: Number.POSITIVE_INFINITY } });
      add({ id: `mission-effect-link-${index}`, polyline: { positions: [origin, destination], width: 3,
        material: new Cesium.PolylineDashMaterialProperty({ color: linkColor.withAlpha(.85), dashLength: 18 }) } });
      add({ id: `mission-effect-pulse-${index}`, position: new Cesium.CallbackProperty(() => {
        const phase = (Date.now() / 1900 + index * .4) % 1;
        return Cesium.Cartesian3.lerp(origin, destination, phase, new Cesium.Cartesian3());
      }, false), point: { pixelSize: 9, color: Cesium.Color.WHITE, outlineColor: linkColor,
        outlineWidth: 3, disableDepthTestDistance: Number.POSITIVE_INFINITY } });
    }
  }
  return { show, clear };
}
