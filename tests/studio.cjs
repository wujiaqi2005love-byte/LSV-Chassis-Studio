// Pure Node.js stdlib VM verification for R8 Studio.html (zero external npm dependencies)
const fs = require('fs'), vm = require('vm'), assert = require('assert');

const html = fs.readFileSync('results/studio/Studio.html', 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];

const nodes = {}, downloads = {}, blobs = [];

function makeMockCtx() {
  let ops = 0;
  return {
    get ops() { return ops; },
    setTransform() { ops++; }, clearRect() { ops++; }, beginPath() { ops++; }, closePath() { ops++; },
    moveTo() { ops++; }, lineTo() { ops++; }, arc() { ops++; }, roundRect() { ops++; },
    fillRect() { ops++; }, fill() { ops++; }, stroke() { ops++; }, save() {}, restore() {},
    translate() {}, scale() {}, transform() {}, setLineDash() {},
    fillText() { ops++; },
    measureText(s) { return {width: String(s).length * 6.5}; },
    createRadialGradient() { return {addColorStop(){}}; },
  };
}

function makeCanvas(w, h) {
  const ctx2d = makeMockCtx();
  return {
    width: w, height: h, clientWidth: w, clientHeight: h,
    style: {}, classList: {toggle(){}},
    getContext() { return ctx2d; },
    toDataURL() { return 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='; },
    getBoundingClientRect: () => ({left: 0, top: 0, width: w, height: h}),
    _ctx: ctx2d,
  };
}

const canvasSizes = {
  loadDeck: [420, 178], roadPreview: [420, 96],
  stage0: [640, 320], stage1: [640, 320],
  timePlot: [1200, 175], radarCanvas: [560, 230],
  psdCanvas: [560, 230], suspCanvas: [560, 230], safetyCanvas: [560, 230],
};

function makeStub(id) {
  if (canvasSizes[id]) return makeCanvas(...canvasSizes[id]);
  const defaults = {
    gainSel: '1', rateSel: '0.6', signalSel: '0', viewSel: '0',
    optArchMode: 'auto_compare', optGoal: 'balanced',
    roadIsoSel: 'D', roughScale: '0.85', roadSpeedKmh: '18', roadLenM: '46', roadSeed: '42',
  };
  return {
    id, children: [], dataset: {}, style: {},
    value: defaults[id] ?? '0',
    checked: id === 'showLoadsChk' || id === 'optAnglesChk',
    innerHTML: '', textContent: '', className: '',
    appendChild(c) { this.children.push(c); },
    querySelectorAll() { return []; },
    classList: {toggle(){}},
    getBoundingClientRect: () => ({left: 0, top: 0, width: 400, height: 150}),
  };
}

const document = {
  getElementById(id) { return nodes[id] || (nodes[id] = makeStub(id)); },
  createElement(tag) {
    if (tag === 'canvas') return makeCanvas(64, 64);
    return {style: {}, click() { downloads[this.download] = blobs.at(-1); }};
  },
};

const ctx = vm.createContext({
  document,
  window: {devicePixelRatio: 1},
  location: {hostname: ''},
  assert, Blob,
  URL: {createObjectURL(b) { blobs.push(b); return 'blob:test'; }, revokeObjectURL(){}},
  setTimeout() { return 1; }, clearTimeout() {},
  requestAnimationFrame() { return 1; }, cancelAnimationFrame() {},
  performance, Math, JSON, Number, String, Boolean, Array, Object, Float64Array, Date, Error,
});

vm.runInContext(script, ctx);

// Verify all 9 canvases executed drawing primitives on startup
for (const cid of Object.keys(canvasSizes)) {
  assert(nodes[cid]._ctx.ops > 15, `Canvas ${cid} should draw primitives`);
}

vm.runInContext(`
  assert(state.pool.length >= 3, 'Expected precomputed baseline + optimized candidates');
  assert(state.scatter.length >= 50, 'Expected scatter records');
  assert.equal(activeCars()[0].trace.frames[0].length, 26);

  state.suspPlotMode = 'dyno'; drawSuspensionChart();
  state.suspPlotMode = 'mr'; drawSuspensionChart();
  state.safetyPlotMode = 'constraints'; drawSafetyOrParetoChart();
  state.safetyPlotMode = 'corners'; drawSafetyOrParetoChart();
  state.safetyPlotMode = 'pareto'; drawSafetyOrParetoChart();

  // Place eccentric custom payload, tilt dampers to 32 deg, switch B to Active EM, add twist road feature
  state.loads.push({id:'heavy_test', name:'测试偏载箱', x:1.48, y:-0.34, z:1.10, mass_kg:130, color:'#dc2626'});
  state.overrides[0].arch_front = 'passive_coil';
  state.overrides[0].angle_lat_front_deg = 32;
  state.overrides[1].arch_front = 'active_em';
  state.overrides[1].angle_lat_front_deg = 24;
  state.road.features.push({type:'twist', s:14, height_mm:95, width_m:2.5, count:3, side:'alt'});
`, ctx);

(async () => {
  await vm.runInContext(`runPairSimulation()`, ctx);
  vm.runInContext(`
    const [a, b] = activeCars();
    assert(Number.isFinite(a.trace.metrics.wk_rms) && a.trace.metrics.wk_rms > 0);
    assert(Number.isFinite(b.trace.metrics.wk_rms) && b.trace.metrics.wk_rms > 0);
    assert.equal(b.arch, 'active_em');
    $('xrayChk').checked = true; paintAll();
    $('xrayChk').checked = false; paintAll();
  `, ctx);

  await vm.runInContext(`runLoadRoadOptimization()`, ctx);
  vm.runInContext(`
    assert(state.pool.length >= 4);
    $('btnCsv').onclick();
    $('btnReport').onclick();
  `, ctx);

  const csvText = await downloads['LSV-R8-golf_cart-trace.csv'].text();
  assert(csvText.split('\n').length > 100);
  assert.equal(csvText.split('\n')[0].split(',').length, 30);

  const repHtml = await downloads['LSV-R8-Report-golf_cart.html'].text();
  assert(repHtml.includes('LSV / R8'));
  assert(repHtml.match(/data:image\/png/g).length >= 5);

  console.log('Passed R8 Studio 3D multi-load, angled multi-architecture, custom road, optimization & export checks');
})().catch(e => { console.error(e); process.exitCode = 1; });
