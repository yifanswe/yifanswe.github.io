// 12 稀疏注意力：Quest（页 min/max 上界）与 MoBA（块均值）各选了哪些页。纯原生 JS + SVG。
(function () {
  var root = document.getElementById('sparse-select');
  if (!root) return;
  var NP = 64, P = 16, D = 32, N = NP * P;
  var seed = 7, mode = 'token', budget = 6;
  function rng(s) { return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = r() || 1e-9, v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  var data;
  function build() {
    var r = rng(seed * 9973 + (mode === 'token' ? 1 : 2));
    var q = [], i, j, p, t;
    for (i = 0; i < D; i++) q.push(gauss(r));
    var qn = Math.sqrt(q.reduce(function (a, b) { return a + b * b; }, 0));
    q = q.map(function (x) { return x / qn * Math.sqrt(D); });
    var K = [];
    for (p = 0; p < NP; p++) {
      var topic = []; for (i = 0; i < D; i++) topic.push(gauss(r));
      for (t = 0; t < P; t++) { var k = []; for (i = 0; i < D; i++) k.push(topic[i] + 0.3 * gauss(r) + (i < 2 ? 3 : 0)); K.push(k); }
    }
    var needles = [];
    while (needles.length < 4) { var c = 1 + Math.floor(r() * (NP - 2)); if (needles.indexOf(c) < 0) needles.push(c); }
    needles.forEach(function (pg) {
      if (mode === 'token') {
        var pos = pg * P + Math.floor(r() * P);
        for (i = 0; i < D; i++) K[pos][i] = q[i] / Math.sqrt(D) * 6 + 0.3 * gauss(r) + (i < 2 ? 3 : 0);
      } else {
        for (t = 0; t < P; t++) for (i = 0; i < D; i++) K[pg * P + t][i] = q[i] / Math.sqrt(D) * 3.5 + 0.3 * gauss(r) + (i < 2 ? 3 : 0);
      }
    });
    // 真实注意力概率
    var s = K.map(function (k) { var a = 0; for (var i = 0; i < D; i++) a += k[i] * q[i]; return a / Math.sqrt(D); });
    var mx = Math.max.apply(null, s), z = 0;
    var pr = s.map(function (x) { var e = Math.exp(x - mx); z += e; return e; }).map(function (e) { return e / z; });
    var mass = [], quest = [], moba = [];
    for (p = 0; p < NP; p++) {
      var m = 0, ub = 0, mean = 0;
      for (t = 0; t < P; t++) m += pr[p * P + t];
      for (i = 0; i < D; i++) {
        var lo = Infinity, hi = -Infinity, sm = 0;
        for (t = 0; t < P; t++) { var v = K[p * P + t][i]; lo = Math.min(lo, v); hi = Math.max(hi, v); sm += v; }
        ub += Math.max(q[i] * lo, q[i] * hi); mean += q[i] * sm / P;
      }
      mass.push(m); quest.push(ub); moba.push(mean);
    }
    data = { mass: mass, quest: quest, moba: moba, needles: needles };
  }
  function topk(sc, k) {
    var idx = sc.map(function (_, i) { return i; }).filter(function (i) { return i !== NP - 1; });
    idx.sort(function (a, b) { return sc[b] - sc[a]; });
    return [NP - 1].concat(idx.slice(0, k - 1)); // 最后一页（当前块）总是保留
  }
  function color(v) { // v in [0,1]
    var l = 96 - 60 * v; return 'hsl(210,70%,' + l + '%)';
  }
  root.innerHTML = '<div class="viz-title">每一行是一种方法对 64 页（每页 16 个 token，共 1024 个）的打分；颜色越深分数越高，粗框=被选中，红点=埋针的页</div>' +
    '<div class="viz-controls">预算（页）<input type="range" min="2" max="24" value="6" id="ss-b"> <span id="ss-bv"></span>' +
    ' <label><input type="radio" name="ss-m" value="token" checked> 针=单个 token</label>' +
    ' <label><input type="radio" name="ss-m" value="block"> 针=整页</label>' +
    ' <button id="ss-new">换一组随机数据</button></div><div id="ss-svg"></div><div class="viz-readout" id="ss-out"></div>';
  function draw() {
    var W = Math.max(320, root.clientWidth || 640), lab = 120, cw = (W - lab - 4) / NP, rh = 30, H = 3 * (rh + 8) + 20;
    var rows = [['真实页质量（Oracle）', data.mass], ['Quest 上界分', data.quest], ['MoBA 块均值分', data.moba]];
    var svg = '<svg width="' + W + '" height="' + H + '" style="max-width:100%">';
    var out = [];
    rows.forEach(function (row, ri) {
      var sc = row[1], mn = Math.min.apply(null, sc), mx = Math.max.apply(null, sc);
      var sel = topk(sc, budget), y = ri * (rh + 8) + 4;
      svg += '<text x="0" y="' + (y + rh * 0.65) + '" font-size="12">' + row[0] + '</text>';
      for (var p = 0; p < NP; p++) {
        var v = (sc[p] - mn) / (mx - mn + 1e-12), x = lab + p * cw, on = sel.indexOf(p) >= 0;
        svg += '<rect x="' + x + '" y="' + y + '" width="' + Math.max(1, cw - 1) + '" height="' + rh + '" fill="' + color(v) + '"' +
          (on ? ' stroke="#d35400" stroke-width="2"' : '') + '><title>页 ' + p + ' 分数 ' + sc[p].toFixed(3) + '</title></rect>';
        if (ri === 0 && data.needles.indexOf(p) >= 0) svg += '<circle cx="' + (x + cw / 2) + '" cy="' + (y - 1) + '" r="3" fill="#c0392b"/>';
      }
      var cap = sel.reduce(function (a, p) { return a + data.mass[p]; }, 0);
      var hit = data.needles.filter(function (p) { return sel.indexOf(p) >= 0; }).length;
      out.push(row[0] + '：召回注意力质量 ' + (cap * 100).toFixed(1) + '%，命中针 ' + hit + '/4');
    });
    svg += '<text x="' + lab + '" y="' + (H - 4) + '" font-size="11">页 0</text><text x="' + (W - 40) + '" y="' + (H - 4) + '" font-size="11">页 63（当前）</text></svg>';
    root.querySelector('#ss-svg').innerHTML = svg;
    root.querySelector('#ss-bv').textContent = budget + ' 页 = ' + budget * P + ' token（' + (budget / NP * 100).toFixed(1) + '%）';
    root.querySelector('#ss-out').innerHTML = out.join('<br>');
  }
  root.querySelector('#ss-b').oninput = function (e) { budget = +e.target.value; draw(); };
  Array.prototype.forEach.call(root.querySelectorAll('input[name=ss-m]'), function (el) { el.onchange = function () { mode = el.value; build(); draw(); }; });
  root.querySelector('#ss-new').onclick = function () { seed++; build(); draw(); };
  window.addEventListener('resize', draw);
  build(); draw();
})();
