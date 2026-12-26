// 18-engine-replay.js — 综合项目：token 预算调度 + 分页 KV + 前缀缓存的逐步回放（只操作 #viz-18-engine）
// 算法与 code/18_capstone/engine.py 相同（简化：无真实模型，只模拟 token 与块）。
(function () {
  var root = document.getElementById('viz-18-engine');
  if (!root) return;
  var BS = 16, NB = 48, MAXSEQ = 8;
  var COLORS = ['#4a7bd0', '#e67e22', '#27ae60', '#8e44ad', '#c0392b', '#16a085', '#d4ac0d', '#7f8c8d', '#2c3e50', '#d35400'];
  // 固定负载：[到达步, 私有 prompt 长度, 输出长度]；开\"共享系统提示\"时每个 prompt 前面加 48 token（3 块）
  var LOAD = [[0, 40, 20], [0, 90, 12], [1, 20, 30], [2, 64, 16], [3, 30, 24], [5, 100, 10], [6, 24, 28], [8, 50, 18], [9, 70, 14], [11, 36, 22]];
  var SYS = 48;
  function el(t, a, h) { var e = document.createElement(t); for (var k in a) e.setAttribute(k, a[k]); if (h != null) e.innerHTML = h; return e; }
  var ctr = el('div', { 'class': 'viz-controls' });
  var bud = el('input', { type: 'range', min: 16, max: 160, step: 16, value: 64 });
  var budLab = el('span');
  var shareBox = el('input', { type: 'checkbox' }); shareBox.checked = true;
  var pcBox = el('input', { type: 'checkbox' }); pcBox.checked = true;
  var bStep = el('button', {}, '单步'), bPlay = el('button', {}, '播放'), bReset = el('button', {}, '重置');
  var l1 = el('label', {}, 'token 预算 '); l1.appendChild(bud); l1.appendChild(budLab);
  var l2 = el('label', {}); l2.appendChild(shareBox); l2.appendChild(document.createTextNode('共享系统提示（48 token）'));
  var l3 = el('label', {}); l3.appendChild(pcBox); l3.appendChild(document.createTextNode('前缀缓存'));
  [el('div', { 'class': 'viz-title' }, '小推理引擎逐步回放：每步的 token 预算怎么分，KV 块池怎么占'), ctr].forEach(function (x) { root.appendChild(x); });
  [l1, l2, l3, bStep, bPlay, bReset].forEach(function (x) { ctr.appendChild(x); });
  var svg = el('svg', { viewBox: '0 0 640 300', width: '100%' }); root.appendChild(svg);
  var out = el('div', { 'class': 'viz-readout' }); root.appendChild(out);
  var st, timer = null;

  function init() {
    st = { t: 0, ref: new Array(NB).fill(0), owner: new Array(NB).fill(-1), free: [], cached: {}, hashOf: {},
      waiting: [], running: [], done: [], hist: [], hit: 0, ptok: 0, pre: 0, preempt: 0 };
    for (var i = 0; i < NB; i++) st.free.push(i);
    LOAD.forEach(function (x, i) {
      var p = (shareBox.checked ? SYS : 0) + x[1];
      st.waiting.push({ id: i, arr: x[0], P: p, G: x[2], out: 0, comp: 0, table: [], ttft: null });
    });
    st.ptok = st.waiting.reduce(function (s, r) { return s + r.P; }, 0);
  }
  function len(r) { return r.P + r.out; }
  function alloc(r) { var b = st.free.shift(); if (b in st.hashOf) { delete st.cached[st.hashOf[b]]; delete st.hashOf[b]; } st.ref[b] = 1; st.owner[b] = r.id; r.table.push(b); }
  function ensure(r, n) { var need = Math.ceil(n / BS) - r.table.length; if (need > st.free.length) return false; for (var i = 0; i < need; i++) alloc(r); return true; }
  function release(r) { r.table.slice().reverse().forEach(function (b) { st.ref[b]--; if (st.ref[b] === 0) st.free.push(b); }); r.table = []; r.comp = 0; }
  function sysBlocks() { return shareBox.checked ? SYS / BS : 0; }
  function match(r) {   // 只有共享系统提示的块会命中（私有部分内容各不相同）
    if (!pcBox.checked) return;
    for (var i = 0; i < sysBlocks(); i++) {
      var b = st.cached['s' + i]; if (b === undefined) break;
      if (st.ref[b] === 0) st.free.splice(st.free.indexOf(b), 1);
      st.ref[b]++; r.table.push(b); r.comp += BS;
    }
    st.hit += r.comp;
  }
  function register(r) {
    if (!pcBox.checked) return;
    for (var i = 0; i < sysBlocks() && (i + 1) * BS <= r.comp; i++) {
      var b = r.table[i];
      if (st.cached['s' + i] === undefined) { st.cached['s' + i] = b; st.hashOf[b] = 's' + i; }
    }
  }
  function step() {
    if (!st.waiting.length && !st.running.length) return;
    var budget = +bud.value, segs = [];
    for (var i = 0; i < st.running.length && budget > 0; i++) {
      var r = st.running[i], n = Math.min(len(r) - r.comp, budget), ok = true;
      while (!ensure(r, r.comp + n)) {
        var v = st.running.pop(); release(v); st.waiting.unshift(v); st.preempt++;
        if (v === r) { ok = false; break; }
      }
      if (!ok) break;
      segs.push([r, n]); budget -= n;
    }
    while (st.waiting.length && budget > 0 && st.running.length < MAXSEQ) {
      var w = st.waiting[0]; if (w.arr > st.t) break;
      if (w.comp === 0 && !w.table.length) match(w);
      var m = Math.min(len(w) - w.comp, budget);
      if (!ensure(w, w.comp + m)) break;
      st.waiting.shift(); st.running.push(w); segs.push([w, m]); budget -= m;
    }
    segs.forEach(function (s) {
      var r = s[0], n = s[1], dec = r.out > 0 && r.comp === len(r) - 1;
      s.push(dec); if (!dec) st.pre += n;
      r.comp += n; register(r);
      if (r.comp === len(r)) { r.out++; if (r.ttft === null) r.ttft = st.t - r.arr; }
    });
    st.hist.push(segs.map(function (s) { return [s[0].id, s[1], s[2]]; }));
    st.running.filter(function (r) { return r.out >= r.G; }).forEach(function (r) { st.running.splice(st.running.indexOf(r), 1); release(r); st.done.push(r); });
    st.t++;
    draw();
  }
  function draw() {
    budLab.textContent = bud.value;
    var s = '', W = 640, X0 = 40;
    // 上：最近 24 步的预算使用（每列一步，按请求着色；斜线=decode token）
    s += '<text x="4" y="14" font-size="12">每步 token（最近 24 步，高度 = token 数，预算 ' + bud.value + '）</text>';
    var H0 = 150, scale = 120 / 160, cw = (W - X0) / 24, start = Math.max(0, st.hist.length - 24);
    s += '<line x1="' + X0 + '" x2="' + W + '" y1="' + (H0 - bud.value * scale) + '" y2="' + (H0 - bud.value * scale) + '" stroke="#c00" stroke-dasharray="4 3"/>';
    for (var k = start; k < st.hist.length; k++) {
      var y = H0, x = X0 + (k - start) * cw;
      st.hist[k].forEach(function (g) {
        var h = g[1] * scale; y -= h;
        s += '<rect x="' + (x + 1) + '" y="' + y + '" width="' + (cw - 2) + '" height="' + Math.max(h, 1.5) + '" fill="' + COLORS[g[0] % 10] + '" opacity="' + (g[2] ? 1 : 0.55) + '"/>';
      });
      s += '<text x="' + (x + cw / 2) + '" y="' + (H0 + 12) + '" font-size="9" text-anchor="middle">' + k + '</text>';
    }
    // 下：块池
    s += '<text x="4" y="185" font-size="12">KV 块池（' + NB + ' 块 × ' + BS + ' token；数字 = 引用计数，灰框 = 空闲但仍在前缀缓存里）</text>';
    var bw = (W - 8) / 24;
    for (var b = 0; b < NB; b++) {
      var bx = 4 + (b % 24) * bw, by = 192 + Math.floor(b / 24) * 44;
      var used = st.ref[b] > 0, inCache = b in st.hashOf;
      s += '<rect x="' + bx + '" y="' + by + '" width="' + (bw - 3) + '" height="38" rx="3" fill="' + (used ? COLORS[st.owner[b] % 10] : '#fff') + '" stroke="' + (inCache ? '#000' : '#bbb') + '" stroke-width="' + (inCache ? 2 : 1) + '"/>';
      if (used) s += '<text x="' + (bx + bw / 2 - 1) + '" y="' + (by + 24) + '" font-size="11" fill="#fff" text-anchor="middle">' + st.ref[b] + '</text>';
    }
    svg.innerHTML = s;
    var usedB = st.ref.filter(function (x) { return x > 0; }).length;
    var tokens = st.running.reduce(function (a, r) { return a + r.comp; }, 0);
    var tt = st.done.map(function (r) { return r.ttft; });
    out.textContent = '步 ' + st.t + '  运行 ' + st.running.length + '  等待 ' + st.waiting.length + '  完成 ' + st.done.length + '/' + LOAD.length +
      '\n块利用率 ' + (usedB ? (100 * tokens / (usedB * BS)).toFixed(0) : 0) + '%（已写 KV ' + tokens + ' / 已分配 ' + usedB * BS + '）  朴素按 256 预留可同时容纳 ' + Math.floor(NB * BS / 256) + ' 个请求' +
      '\n前缀命中 ' + st.hit + '/' + st.ptok + ' prompt token（' + (100 * st.hit / st.ptok).toFixed(0) + '%）  实际 prefill 计算 ' + st.pre + ' token  抢占 ' + st.preempt +
      (tt.length ? '\n已完成请求平均 TTFT ' + (tt.reduce(function (a, b) { return a + b; }, 0) / tt.length).toFixed(1) + ' 步' : '');
  }
  bStep.onclick = step;
  bReset.onclick = function () { if (timer) { clearInterval(timer); timer = null; bPlay.textContent = '播放'; } init(); draw(); };
  bPlay.onclick = function () {
    if (timer) { clearInterval(timer); timer = null; bPlay.textContent = '播放'; return; }
    bPlay.textContent = '暂停';
    timer = setInterval(function () { if (!st.waiting.length && !st.running.length) { clearInterval(timer); timer = null; bPlay.textContent = '播放'; return; } step(); }, 350);
  };
  bud.oninput = function () { budLab.textContent = bud.value; };
  shareBox.onchange = pcBox.onchange = bReset.onclick;
  init(); draw();
})();
