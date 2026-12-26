// 13 线性注意力 vs DeltaNet：状态矩阵 S（d_v × d_k）逐步更新动画。纯原生 JS + SVG。
(function () {
  var root = document.getElementById('state-update');
  if (!root) return;
  var d = 6, beta = 1.0, step = 0, timer = null;
  function rng(s) { return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  var r = rng(42);
  function g() { var u = r() || 1e-9, v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function unit(x) { var n = Math.sqrt(x.reduce(function (a, b) { return a + b * b; }, 0)); return x.map(function (v) { return v / n; }); }
  // 4 个不同的 key，写 10 次：后面会把同一个 key 重新绑定到新 value（"更新事实"）
  var keys = [0, 1, 2, 3].map(function () { var k = []; for (var i = 0; i < d; i++) k.push(g()); return unit(k); });
  var order = [0, 1, 2, 3, 0, 1, 0, 2, 3, 0];
  var seq = order.map(function (ki) { var v = []; for (var i = 0; i < d; i++) v.push(Math.round(g() * 10) / 10); return { ki: ki, k: keys[ki], v: v }; });
  function zeros() { var S = []; for (var i = 0; i < d; i++) { S.push([]); for (var j = 0; j < d; j++) S[i].push(0); } return S; }
  function mv(S, k) { return S.map(function (row) { return row.reduce(function (a, s, j) { return a + s * k[j]; }, 0); }); }
  function states(T) {
    var SL = zeros(), SD = zeros();
    for (var t = 0; t < T; t++) {
      var k = seq[t].k, v = seq[t].v, pred = mv(SD, k), i, j;
      for (i = 0; i < d; i++) for (j = 0; j < d; j++) {
        SL[i][j] += v[i] * k[j];                         // S += v k^T
        SD[i][j] -= beta * (pred[i] - v[i]) * k[j];       // S -= β (S k − v) k^T
      }
    }
    return [SL, SD];
  }
  root.innerHTML = '<div class="viz-title">同一串写入（4 个不同 key，key0 被反复改写）分别进入线性注意力和 DeltaNet 的状态矩阵 S（' + d + '×' + d + '）</div>' +
    '<div class="viz-controls"><button id="su-prev">◀</button><button id="su-play">▶ 播放</button><button id="su-next">▶|</button> ' +
    'β=<input type="range" id="su-beta" min="0.1" max="1" step="0.1" value="1"> <span id="su-bv">1.0</span></div>' +
    '<div id="su-svg"></div><div class="viz-readout" id="su-out"></div>';
  function cell(x) { var a = Math.min(1, Math.abs(x) / 2); return x >= 0 ? 'rgba(41,128,185,' + a + ')' : 'rgba(192,57,43,' + a + ')'; }
  function mat(S, x0, y0, c, title) {
    var s = '<text x="' + x0 + '" y="' + (y0 - 6) + '" font-size="12">' + title + '</text>';
    for (var i = 0; i < d; i++) for (var j = 0; j < d; j++)
      s += '<rect x="' + (x0 + j * c) + '" y="' + (y0 + i * c) + '" width="' + (c - 1) + '" height="' + (c - 1) + '" fill="' + cell(S[i][j]) + '" stroke="#ddd"><title>' + S[i][j].toFixed(2) + '</title></rect>';
    return s;
  }
  function bars(vals, x0, y0, w, color) {
    var s = '', bw = w / d;
    vals.forEach(function (v, i) { var h = Math.max(-1, Math.min(1, v / 2)) * 22; s += '<rect x="' + (x0 + i * bw) + '" y="' + (h > 0 ? y0 - h : y0) + '" width="' + (bw - 2) + '" height="' + Math.abs(h) + '" fill="' + color + '"/>'; });
    return s + '<line x1="' + x0 + '" x2="' + (x0 + w) + '" y1="' + y0 + '" y2="' + y0 + '" stroke="#999"/>';
  }
  function cos(a, b) { var ab = 0, aa = 0, bb = 0; for (var i = 0; i < d; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.sqrt(aa * bb + 1e-12); }
  function draw() {
    var W = Math.max(320, root.clientWidth || 640), c = Math.min(30, (W - 40) / (2 * d + 2)), gap = c * (d + 2);
    var SS = states(step), H = c * d + 140;
    var svg = '<svg width="' + W + '" height="' + H + '" style="max-width:100%">';
    svg += mat(SS[0], 10, 24, c, '线性注意力：S += v kᵀ');
    svg += mat(SS[1], 10 + gap, 24, c, 'DeltaNet：S −= β(S k − v) kᵀ');
    var y = 24 + c * d + 36, txt = [];
    if (step > 0) {
      // 用每个 key 最近一次写入的 value 当"正确答案"，读出 S k 比较
      var latest = {}; for (var t = 0; t < step; t++) latest[seq[t].ki] = seq[t].v;
      var k0 = keys[seq[step - 1].ki], truth = seq[step - 1].v;
      svg += '<text x="10" y="' + (y - 26) + '" font-size="11">用刚写入的 key' + seq[step - 1].ki + ' 查询：灰=正确 value，蓝=读出 S k</text>';
      [0, 1].forEach(function (m) {
        var x0 = 10 + m * gap, out = mv(SS[m], k0);
        svg += bars(truth, x0, y + 10, c * d, '#bbb') + bars(out, x0, y + 70, c * d, '#2980b9');
      });
      [0, 1].forEach(function (m) {
        var cs = Object.keys(latest).map(function (ki) { return cos(mv(SS[m], keys[ki]), latest[ki]); });
        txt.push((m ? 'DeltaNet' : '线性注意力') + '：对所有已写 key 读出与"最新值"的平均余弦 = ' + (cs.reduce(function (a, b) { return a + b; }, 0) / cs.length).toFixed(3));
      });
    }
    svg += '</svg>';
    root.querySelector('#su-svg').innerHTML = svg;
    var cur = step > 0 ? '第 ' + step + '/' + seq.length + ' 步：写入 (key' + seq[step - 1].ki + ', v=[' + seq[step - 1].v.join(', ') + '])' : '第 0 步：S 全零';
    root.querySelector('#su-out').innerHTML = cur + '<br>' + txt.join('<br>');
  }
  function go(s) { step = Math.max(0, Math.min(seq.length, s)); draw(); }
  root.querySelector('#su-prev').onclick = function () { go(step - 1); };
  root.querySelector('#su-next').onclick = function () { go(step + 1); };
  root.querySelector('#su-play').onclick = function () {
    if (timer) { clearInterval(timer); timer = null; return; }
    if (step >= seq.length) step = 0;
    timer = setInterval(function () { if (step >= seq.length) { clearInterval(timer); timer = null; return; } go(step + 1); }, 900);
  };
  root.querySelector('#su-beta').oninput = function (e) { beta = +e.target.value; root.querySelector('#su-bv').textContent = beta.toFixed(1); draw(); };
  window.addEventListener('resize', draw);
  draw();
})();
