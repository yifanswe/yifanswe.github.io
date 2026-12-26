(function () {
  var root = document.getElementById('rope-rotation-viz');
  if (!root) return;
  var D = 128, pairs = [0, 8, 16, 32, 48, 63];
  root.innerHTML =
    '<div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:14px">' +
    '<label>位置 m：<input type="range" min="0" max="10000" value="0" step="1" style="width:220px" data-k="pos"> <b data-k="posv">0</b></label>' +
    '<label>base：<select data-k="base"><option value="10000">10000</option><option value="500000">500000（Llama 3）</option></select></label>' +
    '<label><input type="checkbox" data-k="rel"> 同时画 k 在位置 m−Δ（Δ=<input type="number" value="5" min="0" max="5000" style="width:60px" data-k="delta">）</label>' +
    '</div><div data-k="grid" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:8px"></div>' +
    '<div data-k="note" style="font-size:13px;color:#666;margin-top:6px"></div>';
  function q(k) { return root.querySelector('[data-k="' + k + '"]'); }
  function draw() {
    var m = +q('pos').value, base = +q('base').value, rel = q('rel').checked, dl = +q('delta').value;
    q('posv').textContent = m;
    var html = '';
    pairs.forEach(function (i) {
      var th = Math.pow(base, -2 * i / D), a = m * th, wl = 2 * Math.PI / th;
      var x = 55 * Math.cos(a), y = -55 * Math.sin(a);
      var s = '<svg viewBox="-70 -70 140 140" style="width:100%;max-width:150px">' +
        '<circle r="55" fill="none" stroke="#ccc"/><line x1="-65" x2="65" stroke="#eee"/><line y1="-65" y2="65" stroke="#eee"/>' +
        '<line x1="0" y1="0" x2="55" y2="0" stroke="#bbb" stroke-dasharray="3 3"/>' +
        '<line x1="0" y1="0" x2="' + x + '" y2="' + y + '" stroke="#d33" stroke-width="3"/>';
      if (rel) {
        var b = (m - dl) * th;
        s += '<line x1="0" y1="0" x2="' + 55 * Math.cos(b) + '" y2="' + (-55 * Math.sin(b)) + '" stroke="#36c" stroke-width="3"/>';
      }
      s += '</svg>';
      html += '<div style="text-align:center;font-size:12px">' + s +
        '<div>第 ' + i + ' 对（维度 ' + 2 * i + ',' + (2 * i + 1) + '）</div>' +
        '<div>θ=' + th.toExponential(2) + '，波长 ' + (wl < 1e4 ? wl.toFixed(1) : Math.round(wl).toLocaleString()) + '</div>' +
        '<div>角度 ' + ((a * 180 / Math.PI) % 360).toFixed(1) + '°' + (rel ? '，夹角 ' + ((dl * th * 180 / Math.PI) % 360).toFixed(1) + '°' : '') + '</div></div>';
    });
    q('grid').innerHTML = html;
    q('note').textContent = '红：q 在位置 m 被旋转后的方向（起点为虚线）。' + (rel ? '蓝：k 在位置 m−Δ。拖动 m 时红蓝一起转，夹角只取决于 Δ —— 这就是 q·k 只依赖相对位置。' : '高频对（第 0 对）几个 token 就转一圈；低频对（第 63 对）在几千 token 内几乎不动。');
  }
  root.addEventListener('input', draw);
  draw();
})();
