// 07 Serving: paged KV block pool + block tables as requests arrive, decode, finish; optional prefix sharing.
(function () {
  var root = document.getElementById('viz-07-block-table');
  if (!root) return;
  var NB = 48, BS = 4;                 // 48 physical blocks, 4 tokens per block (tiny, for display)
  var COLORS = ['#4a7bd0', '#e67e22', '#27ae60', '#8e44ad', '#c0392b', '#16a085', '#d4ac0d', '#7f8c8d'];
  // scripted arrivals: [step, prompt tokens, output tokens, shares system prompt?]
  var SCRIPT = [[0, 10, 6, 1], [1, 7, 12, 0], [2, 10, 4, 1], [4, 14, 8, 0], [5, 10, 9, 1], [7, 6, 5, 0], [9, 10, 7, 1], [11, 18, 6, 0]];
  var SYS = 8;                         // shared system prompt = 8 tokens = 2 full blocks
  var st, share = true, timer = null;

  function init() {
    st = { t: 0, ref: new Array(NB).fill(0), fill: new Array(NB).fill(0), owner: new Array(NB).fill(-1),
           free: Array.from({ length: NB }, function (_, i) { return i; }), reqs: [], log: [], sysBlocks: null, nextId: 0 };
  }
  function alloc(rid) { var b = st.free.shift(); st.ref[b] = 1; st.fill[b] = 0; st.owner[b] = rid; return b; }
  function release(r) {
    r.table.forEach(function (b) {
      st.ref[b]--;
      if (st.ref[b] === 0) { st.free.push(b); st.owner[b] = -1; st.fill[b] = 0; if (st.sysBlocks && st.sysBlocks.indexOf(b) >= 0) st.sysBlocks = null; }
    });
  }
  function appendTokens(r, n) {
    for (var i = 0; i < n; i++) {
      var pos = r.len;
      if (pos % BS === 0) { if (!st.free.length) return false; r.table.push(alloc(r.id)); }
      var b = r.table[r.table.length - 1];
      st.fill[b] = Math.max(st.fill[b], pos % BS + 1); r.len++;
    }
    return true;
  }
  function stepOnce() {
    // 1) arrivals (prefill whole prompt in one step for simplicity)
    SCRIPT.forEach(function (a) {
      if (a[0] !== st.t) return;
      var r = { id: st.nextId++, prompt: a[1], out: a[2], gen: 0, len: 0, table: [], sys: a[3] && share, color: COLORS[st.nextId % COLORS.length] };
      var need = Math.ceil(a[1] / BS) - (r.sys && st.sysBlocks ? 2 : 0);
      if (need > st.free.length) { st.log.push('t=' + st.t + ' 请求 R' + r.id + ' 块不够，留在等待队列（简化：直接丢弃）'); return; }
      if (r.sys && st.sysBlocks) {           // prefix hit: reuse 2 full blocks, ref count +1
        st.sysBlocks.forEach(function (b) { st.ref[b]++; r.table.push(b); });
        r.len = SYS;
        st.log.push('t=' + st.t + ' R' + r.id + ' 到达，命中共享前缀：复用块 ' + st.sysBlocks.join(',') + '（引用计数 +1）');
      } else st.log.push('t=' + st.t + ' R' + r.id + ' 到达，prompt ' + a[1] + ' token，需要 ' + Math.ceil(a[1] / BS) + ' 块');
      appendTokens(r, a[1] - r.len);
      if (r.sys && !st.sysBlocks) st.sysBlocks = r.table.slice(0, 2);
      st.reqs.push(r);
    });
    // 2) one decode token for every running request (continuous batching: one iteration)
    st.reqs.forEach(function (r) { if (r.len >= r.prompt) { if (appendTokens(r, 1)) r.gen++; } });
    // 3) finish
    st.reqs = st.reqs.filter(function (r) {
      if (r.gen >= r.out) { release(r); st.log.push('t=' + st.t + ' R' + r.id + ' 生成完 ' + r.out + ' token，归还块；下一步就有新请求能用'); return false; }
      return true;
    });
    st.t++;
  }

  root.innerHTML = '<div class="viz-title">分页 KV：物理块池与每个请求的块表（每块 4 个 token，共 48 块）</div>' +
    '<div class="viz-controls"><button data-a="step">前进一步（一次迭代）</button><button data-a="play">自动播放</button>' +
    '<button data-a="reset">重置</button><label><input type="checkbox" checked data-a="share"> 前缀缓存（共享系统提示的 2 个整块）</label></div>' +
    '<svg viewBox="0 0 640 330" width="100%"></svg><div class="viz-readout"></div>';
  var svg = root.querySelector('svg'), ro = root.querySelector('.viz-readout'), NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; svg.appendChild(e); return e; }
  function colorOf(b) { var r = st.reqs.filter(function (q) { return q.id === st.owner[b]; })[0]; return r ? r.color : '#999'; }
  function draw() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    el('text', { x: 10, y: 16, 'font-size': 12 }, '物理块池（GPU 显存里一整块预分配的 KV 张量，按块编号）  t = ' + st.t);
    var cw = 39, cols = 16;
    for (var b = 0; b < NB; b++) {
      var x = 10 + (b % cols) * cw, y = 26 + Math.floor(b / cols) * 46;
      var used = st.ref[b] > 0;
      el('rect', { x: x, y: y, width: cw - 4, height: 40, rx: 3, fill: used ? '#fff' : '#f2f2f2', stroke: used ? colorOf(b) : '#ccc', 'stroke-width': used ? 2 : 1 });
      for (var s = 0; s < BS; s++) el('rect', { x: x + 3 + s * 8, y: y + 20, width: 6, height: 14, fill: (used && s < st.fill[b]) ? colorOf(b) : '#e4e4e4' });
      el('text', { x: x + 3, y: y + 13, 'font-size': 9 }, '#' + b + (st.ref[b] > 1 ? ' ×' + st.ref[b] : ''));
    }
    var y0 = 180;
    el('text', { x: 10, y: y0, 'font-size': 12 }, '块表（逻辑块号 → 物理块号）');
    st.reqs.slice(0, 6).forEach(function (r, i) {
      var y = y0 + 14 + i * 22;
      el('text', { x: 10, y: y + 11, 'font-size': 11, fill: r.color }, 'R' + r.id + ' ' + r.len + ' tok');
      r.table.forEach(function (pb, j) {
        el('rect', { x: 80 + j * 30, y: y, width: 27, height: 16, fill: '#fff', stroke: r.color });
        el('text', { x: 83 + j * 30, y: y + 12, 'font-size': 10 }, pb);
      });
    });
    var used = st.ref.filter(function (x) { return x > 0; }).length;
    var live = 0; st.reqs.forEach(function (r) { live += r.len; });
    var shared = st.ref.filter(function (x) { return x > 1; }).length;
    var reserve = st.reqs.length * 40;
    ro.textContent = '已用块 ' + used + '/' + NB + '，空闲 ' + st.free.length + '；共享块（引用计数>1）' + shared +
      '\n各请求 token 合计 ' + live + '（共享块按请求重复计）；若每个请求按最大长度 40 token 预留连续空间，需要 ' + reserve + ' 个槽位 = ' + Math.ceil(reserve / BS) + ' 块' +
      '\n' + st.log.slice(-4).join('\n');
  }
  root.querySelector('.viz-controls').addEventListener('click', function (e) {
    var a = e.target.getAttribute('data-a');
    if (a === 'step') stepOnce();
    if (a === 'reset') { init(); if (timer) { clearInterval(timer); timer = null; } }
    if (a === 'share') { share = e.target.checked; init(); }
    if (a === 'play') {
      if (timer) { clearInterval(timer); timer = null; }
      else timer = setInterval(function () { stepOnce(); draw(); if (st.t > 30) { clearInterval(timer); timer = null; } }, 700);
    }
    draw();
  });
  init(); draw();
})();
