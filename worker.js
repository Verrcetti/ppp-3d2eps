/* PPP.3D2EPS engine worker: Pyodide (Python in the browser) + numpy + shapely + our engine (engine/*). Cached offline by sw.js. */
importScripts('pyodide/pyodide.js');
let py = null, ready = null;
const ENGINE = ['eps.py', 'mass.py', 'raster.py', 'check_mass.py', 'app.py', 'font.json', 'stepread.py', 'flat2.py', 'label.py', 'toeps.py', 'dxfw.py', 'glyphs.json', 'unroll.py'];
function boot(v) {
  if (!ready) ready = (async () => {
    postMessage({ t: 'status', msg: 'กำลังโหลดเครื่องคำนวณ (Python)…' });
    py = await loadPyodide({ indexURL: new URL('pyodide/', location.href).href });
    postMessage({ t: 'status', msg: 'กำลังโหลด numpy + shapely…' });
    await py.loadPackage(['numpy', 'shapely']);
    py.FS.mkdirTree('/eng');
    for (const f of ENGINE) {
      const r = await fetch('engine/' + f + '?v=' + v);
      if (!r.ok) throw new Error('โหลด engine/' + f + ' ไม่ได้');
      py.FS.writeFile('/eng/' + f, await r.text());
    }
    py.runPython('import sys; sys.path.insert(0, "/eng"); import app');
    postMessage({ t: 'ready' });
  })();
  return ready;
}
onmessage = async (e) => {
  const m = e.data;
  try {
    await boot(m.v || '');
    if (m.t === 'open') {
      py.FS.writeFile('/in.step', new Uint8Array(m.buf));
      py.globals.set('NAME', m.name);
      postMessage({ t: 'res', id: m.id, res: JSON.parse(py.runPython('app.open_step(open("/in.step","rb").read(), NAME)')) });
    } else if (m.t === 'labels') {
      py.globals.set('JS', m.js);
      postMessage({ t: 'res', id: m.id, res: JSON.parse(py.runPython('app.set_labels(JS)')) });
    } else if (m.t === 'dxf') {
      const b = py.runPython('app.dxf_zip()'); const u = b.toJs(); b.destroy();
      const buf = u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength);
      postMessage({ t: 'res', id: m.id, res: buf }, [buf]);
    } else if (m.t === 'row') {
      postMessage({ t: 'res', id: m.id, res: JSON.parse(py.runPython(`app.table_row(${m.n | 0})`)) });
    } else if (m.t === 'orient') {
      postMessage({ t: 'res', id: m.id, res: JSON.parse(py.runPython(`app.set_orient(${JSON.stringify(String(m.o || 'auto'))})`)) });
    } else if (m.t === 'make') {
      postMessage({ t: 'res', id: m.id, res: JSON.parse(py.runPython(`app.make(${m.n | 0})`)) });
    } else if (m.t === 'eps') {
      const b = py.runPython('app.last_eps()'); const u = b.toJs(); b.destroy();
      const buf = u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength);
      postMessage({ t: 'res', id: m.id, res: buf }, [buf]);
    }
  } catch (err) {
    postMessage({ t: 'error', id: m.id, msg: String(err && err.message || err) });
  }
};
