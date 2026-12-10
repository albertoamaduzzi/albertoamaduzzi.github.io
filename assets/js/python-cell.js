// Runnable Python cells for the tutorials, powered by Pyodide (loaded on first Run).
(function () {
  if (window.__pyCellInit) return;
  window.__pyCellInit = true;

  var PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js';
  var pyodideReady = null;

  function loadPyodideOnce() {
    if (pyodideReady) return pyodideReady;
    pyodideReady = new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = PYODIDE_URL;
      s.onload = function () { window.loadPyodide().then(resolve, reject); };
      s.onerror = function () { reject(new Error('Could not load Pyodide (are you offline?)')); };
      document.head.appendChild(s);
    });
    return pyodideReady;
  }

  // Shows every open matplotlib figure as a PNG, then closes them.
  var FIGURES = [
    'import sys',
    '_figs = []',
    'if "matplotlib" in sys.modules:',
    '    import io, base64',
    '    import matplotlib.pyplot as _plt',
    '    for _n in _plt.get_fignums():',
    '        _b = io.BytesIO()',
    '        _plt.figure(_n).savefig(_b, format="png", dpi=110, bbox_inches="tight")',
    '        _figs.append(base64.b64encode(_b.getvalue()).decode())',
    '    _plt.close("all")',
    '_figs'
  ].join('\n');

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  async function run(cell) {
    var btn = cell.querySelector('.py-cell__run');
    var out = cell.querySelector('.py-cell__out');
    var code = cell.querySelector('.py-cell__code').value;
    var pkgs = (cell.dataset.packages || '').split(',').map(function (p) { return p.trim(); }).filter(Boolean);
    btn.disabled = true;
    out.innerHTML = '';
    var status = el('pre', null, 'Loading Python (first run takes a few seconds)…');
    out.appendChild(status);
    var lines = [];
    try {
      var py = await loadPyodideOnce();
      if (pkgs.length) { status.textContent = 'Loading ' + pkgs.join(', ') + '…'; await py.loadPackage(pkgs); }
      if (pkgs.indexOf('matplotlib') >= 0) await py.runPythonAsync('import matplotlib; matplotlib.use("agg")');
      status.textContent = 'Running…';
      py.setStdout({ batched: function (s) { lines.push(s); } });
      py.setStderr({ batched: function (s) { if (!/^Matplotlib is building the font cache/.test(s)) lines.push(s); } });
      await py.runPythonAsync(code);
      var figs = (await py.runPythonAsync(FIGURES)).toJs();
      out.innerHTML = '';
      if (lines.length) out.appendChild(el('pre', null, lines.join('\n')));
      figs.forEach(function (b64) { var img = el('img'); img.alt = 'Figure produced by the code'; img.src = 'data:image/png;base64,' + b64; out.appendChild(img); });
      if (!lines.length && !figs.length) out.appendChild(el('pre', null, '(no output)'));
    } catch (e) {
      out.innerHTML = '';
      if (lines.length) out.appendChild(el('pre', null, lines.join('\n')));
      out.appendChild(el('pre', 'err', String(e.message || e)));
    } finally {
      btn.disabled = false;
    }
  }

  function init() {
    document.querySelectorAll('.py-cell').forEach(function (cell) {
      cell.querySelector('.py-cell__run').addEventListener('click', function () { run(cell); });
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
