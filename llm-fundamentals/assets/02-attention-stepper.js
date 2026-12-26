(function () {
  var root = document.getElementById('viz-02-attn');
  if (!root) return;
  var toks = ['T', 'o', ' ', 'b', 'e'];
  var T = toks.length, d = 4;
  // 固定的小嵌入 X: [T, d] 和投影 Wq/Wk/Wv: [d, d]，便于复现
  var X = [[1, 0, 1, 0], [0, 2, 0, 1], [1, 1, 0, 0], [0, 1, 2, 1], [2, 0, 0, 1]];
  var Wq = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]];
  var Wk = [[1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]];
  var Wv = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  function mm(A, B) { return A.map(function (r) { return B[0].map(function (_, j) { var s = 0; for (var k = 0; k < r.length; k++) s += r[k] * B[k][j]; return s; }); }); }
  function tr(A) { return A[0].map(function (_, j) { return A.map(function (r) { return r[j]; }); }); }
  var Q = mm(X, Wq), K = mm(X, Wk), Vm = mm(X, Wv);
  var useScale = true, step = 0;
  function compute() {
    var S = mm(Q, tr(K));
    var c = useScale ? Math.sqrt(d) : 1;
    var Ss = S.map(function (r) { return r.map(function (v) { return v / c; }); });
    var M = Ss.map(function (r, i) { return r.map(function (v, j) { return j > i ? -Infinity : v; }); });
    var W = M.map(function (r) { var m = Math.max.apply(null, r); var e = r.map(function (v) { return Math.exp(v - m); }); var s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / s; }); });
    var O = mm(W, Vm);
    return { S: S, Ss: Ss, M: M, W: W, O: O };
  }
  var steps = [
    ['① 投影：Q = X·Wq，K = X·Wk，V = X·Wv', 'Q 的 shape 是 [T, d] = [5, 4]。每行是一个位置的查询向量。', function (r) { return [['Q [5,4]', Q, 'row'], ['K [5,4]', K, 'row'], ['V [5,4]', Vm, 'row']]; }],
    ['② 打分：S = Q·Kᵀ', 'S 的 shape 是 [T, T] = [5, 5]。S[i][j] 是位置 i 的 q 和位置 j 的 k 的点积。', function (r) { return [['S = QKᵀ [5,5]', r.S, 'grid']]; }],
    ['③ 缩放：S / √d', '', function (r) { return [[useScale ? 'S / √4 = S / 2' : '未缩放（练习用）', r.Ss, 'grid']]; }],
    ['④ 因果掩码：j > i 的位置置为 −∞', '位置 i 只能看见 0..i。上三角被掩掉，softmax 后权重为 0。', function (r) { return [['掩码后 [5,5]', r.M, 'grid']]; }],
    ['⑤ 按行 softmax：每行变成和为 1 的权重', '', function (r) { return [['注意力权重 A [5,5]', r.W, 'heat']]; }],
    ['⑥ 加权求和：O = A·V', 'O 的 shape 是 [T, d] = [5, 4]。第 i 行是 V 的前 i+1 行的加权平均。', function (r) { return [['输出 O [5,4]', r.O, 'row']]; }]
  ];
  function fmt(v) { if (v === -Infinity) return '−∞'; return Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2); }
  function matSVG(title, A, mode) {
    var rows = A.length, cols = A[0].length, cw = 46, ch = 26, lx = 22, ty = 36;
    var w = lx + cols * cw + 4, h = ty + rows * ch + 4;
    var s = '<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;max-width:' + (w * 1.3) + 'px;font:11px sans-serif">';
    s += '<text x="' + lx + '" y="12" font-weight="bold">' + title + '</text>';
    var showCols = (cols === T);
    for (var j = 0; j < cols; j++) s += '<text x="' + (lx + j * cw + cw / 2) + '" y="' + (ty - 6) + '" text-anchor="middle" fill="#888">' + (showCols ? JSON.stringify(toks[j]) : 'd' + j) + '</text>';
    for (var i = 0; i < rows; i++) {
      s += '<text x="' + (lx - 4) + '" y="' + (ty + i * ch + 17) + '" text-anchor="end" fill="#888">' + JSON.stringify(toks[i]) + '</text>';
      for (j = 0; j < cols; j++) {
        var v = A[i][j], fill = '#f7f7f7', col = '#222';
        if (v === -Infinity) { fill = '#ddd'; col = '#999'; }
        else if (mode === 'heat') { fill = 'rgba(37,99,235,' + (0.08 + 0.9 * v).toFixed(2) + ')'; if (v > 0.5) col = '#fff'; }
        s += '<rect x="' + (lx + j * cw) + '" y="' + (ty + i * ch) + '" width="' + (cw - 2) + '" height="' + (ch - 2) + '" fill="' + fill + '"/>';
        s += '<text x="' + (lx + j * cw + cw / 2 - 1) + '" y="' + (ty + i * ch + 17) + '" text-anchor="middle" fill="' + col + '">' + fmt(v) + '</text>';
      }
    }
    return s + '</svg>';
  }
  root.innerHTML = '<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px">' +
    '<button data-a="prev">上一步</button><button data-a="next">下一步</button>' +
    '<label><input type="checkbox" checked data-a="scale"> 除以 √d</label>' +
    '<span data-r="pos" style="color:#666"></span></div>' +
    '<div data-r="title" style="font-weight:bold"></div><div data-r="note" style="color:#555;margin:4px 0"></div>' +
    '<div data-r="mats" style="display:flex;flex-wrap:wrap;gap:12px"></div>';
  function render() {
    var r = compute(), st = steps[step];
    root.querySelector('[data-r=pos]').textContent = '第 ' + (step + 1) + ' / ' + steps.length + ' 步　输入 "To be"，T=5，d=4，单头';
    root.querySelector('[data-r=title]').textContent = st[0];
    var note = st[1];
    if (step === 2) note = useScale ? '点积的方差约随 d 线性增长，除以 √d 把它拉回 1 附近，避免 softmax 饱和。' : '不缩放时，下一步 softmax 的输入更大，权重更接近 one-hot。对比勾选前后的第 ⑤ 步。';
    if (step === 4) { var mx = Math.max.apply(null, r.W[4]); note = '最后一行（"e"）的最大权重 = ' + mx.toFixed(3) + '。灰色是被掩掉的未来位置。'; }
    root.querySelector('[data-r=note]').textContent = note;
    root.querySelector('[data-r=mats]').innerHTML = st[2](r).map(function (m) { return '<div style="flex:1 1 220px">' + matSVG(m[0], m[1], m[2]) + '</div>'; }).join('');
  }
  root.addEventListener('click', function (e) {
    var a = e.target.getAttribute('data-a');
    if (a === 'prev') step = Math.max(0, step - 1);
    if (a === 'next') step = Math.min(steps.length - 1, step + 1);
    render();
  });
  root.addEventListener('change', function (e) { if (e.target.getAttribute('data-a') === 'scale') { useScale = e.target.checked; render(); } });
  render();
})();
