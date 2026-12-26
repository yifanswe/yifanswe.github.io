// 06 FlashAttention: K/V tiles sweep over one Q block; running max m, running sum l and accumulator update.
(function () {
  var root = document.getElementById('viz-06-flash-tiles');
  if (!root) return;
  // one query row: 16 scores s_j = q·k_j/sqrt(d), and a 1-d value v_j per key (keeps the accumulator a scalar)
  var S = [1.0, 3.0, 2.0, 0.5, 5.0, 4.0, 0.0, 2.5, 1.5, 6.0, 3.5, 2.0, 0.5, 1.0, 4.5, 3.0];
  var V = [2, -1, 0, 1, 3, -2, 1, 0, 1, 4, -1, 2, 0, 1, -3, 2];
  var BC = 4, TC = S.length / BC, TR = 4;
  var step = 0, timer = null;

  function fmt(x, n) { return (x === -Infinity) ? '-∞' : x.toFixed(n === undefined ? 3 : n); }
  function states() {
    var out = [{ m: -Infinity, l: 0, acc: 0 }];
    var m = -Infinity, l = 0, acc = 0;
    for (var j = 0; j < TC; j++) {
      var blk = S.slice(j * BC, (j + 1) * BC), vb = V.slice(j * BC, (j + 1) * BC);
      var mloc = Math.max.apply(null, blk), mn = Math.max(m, mloc);
      var alpha = (m === -Infinity) ? 0 : Math.exp(m - mn);
      var ps = blk.map(function (s) { return Math.exp(s - mn); });
      var psum = ps.reduce(function (a, b) { return a + b; }, 0);
      var pv = ps.reduce(function (a, p, i) { return a + p * vb[i]; }, 0);
      l = alpha * l + psum; acc = alpha * acc + pv;
      out.push({ m: mn, l: l, acc: acc, mold: m, mloc: mloc, alpha: alpha, psum: psum, pv: pv });
      m = mn;
    }
    return out;
  }
  var ST = states();
  var mx = Math.max.apply(null, S);
  var exact = S.reduce(function (a, s, i) { return a + Math.exp(s - mx) * V[i]; }, 0) /
              S.reduce(function (a, s) { return a + Math.exp(s - mx); }, 0);

  root.innerHTML = '<div class="viz-title">一个 Q 块沿 K/V 块逐块扫过：在线 softmax 的 m、l、acc 怎么更新</div>' +
    '<div class="viz-controls"><button data-a="prev">上一步</button><button data-a="next">下一步</button>' +
    '<button data-a="play">自动播放</button><button data-a="reset">重置</button></div>' +
    '<svg viewBox="0 0 640 300" width="100%"></svg><div class="viz-readout"></div>';
  var svg = root.querySelector('svg'), ro = root.querySelector('.viz-readout');
  var NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    svg.appendChild(e); return e;
  }
  function draw() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    // left: tile grid Q blocks x K/V blocks (FA2: each Q block row is one GPU thread block)
    el('text', { x: 10, y: 18, 'font-size': 12 }, 'S 的分块：行 = Q 块（每行一个线程块，并行），列 = K/V 块');
    var cw = 44, x0 = 20, y0 = 30;
    for (var i = 0; i < TR; i++) for (var j = 0; j < TC; j++) {
      var done = j < step, cur = j === step - 1;
      el('rect', { x: x0 + j * cw, y: y0 + i * cw, width: cw - 4, height: cw - 4, rx: 3,
        fill: cur ? '#f0a030' : (done ? '#9cc3e6' : '#eee'), stroke: '#777' });
      el('text', { x: x0 + j * cw + 6, y: y0 + i * cw + 24, 'font-size': 10 }, 'S' + i + ',' + j);
    }
    el('text', { x: 20, y: y0 + TR * cw + 16, 'font-size': 11 }, '每块 [Br, Bc]，只在 SRAM 里存在；');
    el('text', { x: 20, y: y0 + TR * cw + 31, 'font-size': 11 }, '橙色 = 当前块，蓝色 = 已处理并丢弃');
    // right: one query row, 16 scores as bars
    var bx = 220, by = 40, bw = 24, base = 150;
    el('text', { x: bx, y: 18, 'font-size': 12 }, '取 Q 块中的一行：16 个分数 s_j（柱高）和 v_j（柱下数字）');
    for (var k = 0; k < S.length; k++) {
      var blkIdx = Math.floor(k / BC), seen = blkIdx < step, cur2 = blkIdx === step - 1;
      var h = S[k] * 16;
      el('rect', { x: bx + k * bw, y: base - h, width: bw - 3, height: Math.max(h, 1),
        fill: cur2 ? '#f0a030' : (seen ? '#4a7bd0' : '#ccc') });
      el('text', { x: bx + k * bw + 2, y: base - h - 3, 'font-size': 9 }, S[k]);
      el('text', { x: bx + k * bw + 4, y: base + 12, 'font-size': 9, fill: '#555' }, V[k]);
    }
    for (var b = 0; b <= TC; b++) el('line', { x1: bx + b * BC * bw - 1.5, y1: by, x2: bx + b * BC * bw - 1.5, y2: base + 16, stroke: '#999', 'stroke-dasharray': '3,3' });
    var s = ST[step];
    if (step > 0 && s.m !== -Infinity) {
      var ym = base - s.m * 16;
      el('line', { x1: bx, y1: ym, x2: bx + S.length * bw, y2: ym, stroke: '#c0392b', 'stroke-width': 1.5 });
      el('text', { x: bx + S.length * bw - 70, y: ym - 4, 'font-size': 11, fill: '#c0392b' }, '运行最大值 m=' + fmt(s.m, 1));
    }
    // state boxes
    var sy = 190;
    var items = [['m（运行最大值）', fmt(s.m, 2)], ['l（运行指数和）', fmt(s.l)], ['acc（未归一化输出）', fmt(s.acc)],
                 ['acc / l（当前估计）', step ? fmt(s.acc / s.l) : '—'], ['精确答案', fmt(exact)]];
    for (var t = 0; t < items.length; t++) {
      el('rect', { x: 20 + t * 122, y: sy, width: 116, height: 48, rx: 4, fill: t === 4 ? '#f1f8f4' : '#fff', stroke: '#999' });
      el('text', { x: 26 + t * 122, y: sy + 18, 'font-size': 11 }, items[t][0]);
      el('text', { x: 26 + t * 122, y: sy + 38, 'font-size': 14, 'font-weight': 600 }, items[t][1]);
    }
    el('text', { x: 20, y: 268, 'font-size': 11 }, '块 j 的更新：m_new = max(m, max(s_块))；α = exp(m − m_new)；');
    el('text', { x: 20, y: 284, 'font-size': 11 }, 'l ← α·l + Σexp(s − m_new)；acc ← α·acc + Σexp(s − m_new)·v。最后输出 acc / l。');
    if (step === 0) ro.textContent = '初始：m = -∞, l = 0, acc = 0。点“下一步”载入第 1 个 K/V 块。';
    else ro.textContent = '第 ' + step + ' 块：块内最大值 ' + fmt(s.mloc, 1) + '，m 从 ' + fmt(s.mold, 1) + ' 变为 ' + fmt(s.m, 1) +
      '，α = exp(' + fmt(s.mold, 1) + ' − ' + fmt(s.m, 1) + ') = ' + fmt(s.alpha, 4) +
      (s.alpha === 1 ? '（最大值没变，旧状态不用缩放）' : (s.alpha === 0 ? '（第一块，没有旧状态）' : '（最大值变大，旧的 l 和 acc 都乘 α）')) +
      '\n本块 Σexp(s−m) = ' + fmt(s.psum) + '，Σexp(s−m)·v = ' + fmt(s.pv) +
      (step === TC ? '\n扫完全部 K/V 块：acc/l = ' + fmt(s.acc / s.l, 6) + '，与一次性 softmax 的结果 ' + fmt(exact, 6) + ' 相同。' : '');
  }
  root.querySelector('.viz-controls').addEventListener('click', function (e) {
    var a = e.target.getAttribute('data-a');
    if (!a) return;
    if (a === 'next') step = Math.min(TC, step + 1);
    if (a === 'prev') step = Math.max(0, step - 1);
    if (a === 'reset') { step = 0; if (timer) { clearInterval(timer); timer = null; } }
    if (a === 'play') {
      if (timer) { clearInterval(timer); timer = null; }
      else { step = 0; timer = setInterval(function () { step++; draw(); if (step >= TC) { clearInterval(timer); timer = null; } }, 1300); }
    }
    draw();
  });
  draw();
})();
