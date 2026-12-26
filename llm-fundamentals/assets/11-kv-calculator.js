(function () {
  var root = document.getElementById('kv-calculator-viz');
  if (!root) return;
  function inp(k, v, w) { return '<input type="number" data-k="' + k + '" value="' + v + '" style="width:' + (w || 60) + 'px">'; }
  root.innerHTML =
    '<div style="display:flex;flex-wrap:wrap;gap:10px;font-size:14px">' +
    '<label>层数 ' + inp('L', 61) + '</label><label>query 头数 ' + inp('H', 128) + '</label>' +
    '<label>head_dim ' + inp('hd', 128) + '</label><label>GQA 组数 ' + inp('G', 8) + '</label>' +
    '<label>MLA d_c ' + inp('dc', 512) + '</label><label>MLA d_R ' + inp('dr', 64) + '</label>' +
    '<label>CSA/HCA 条目维度 ' + inp('he', 512) + '</label><label>CSA m ' + inp('m', 4) + '</label><label>HCA m\' ' + inp('m2', 128) + '</label>' +
    '<label>上下文 token ' + inp('T', 1000000, 100) + '</label>' +
    '<label>dtype <select data-k="dt"><option value="2">BF16 (2B)</option><option value="1">FP8 (1B)</option><option value="0.5">INT4/FP4 (0.5B)</option></select></label>' +
    '</div><div data-k="out" style="margin-top:10px;overflow-x:auto"></div>' +
    '<div style="font-size:12px;color:#666">前四行的字节数 = 元素数 × 所选 dtype。CSA/HCA 行不随 dtype 变：按 DeepSeek-V4 报告 2.3.4 节的混合精度（KV 条目里 RoPE 64 维 BF16、其余 FP8；128 维 indexer key 按 FP4=0.5 字节），层序按 V4-Pro 的 config：前 2 层 HCA，之后 CSA、HCA 交错（61 层时 30 层 CSA、31 层 HCA）；忽略每请求固定的 128 token 滑窗。这是作者按结构推算的近似值，不是报告数字。</div>';
  function q(k) { return root.querySelector('[data-k="' + k + '"]'); }
  function fmt(b) {
    var u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'], i = 0;
    while (b >= 1024 && i < 4) { b /= 1024; i++; }
    return b.toFixed(b < 10 ? 2 : 1) + ' ' + u[i];
  }
  function draw() {
    var L = +q('L').value, H = +q('H').value, hd = +q('hd').value, G = +q('G').value, dc = +q('dc').value,
      dr = +q('dr').value, he = +q('he').value, m = +q('m').value, m2 = +q('m2').value, T = +q('T').value, bp = +q('dt').value;
    // rows: [名称, 公式, 每 token 字节数]
    var nc = Math.max(0, Math.ceil((L - 2) / 2)), nh = L - nc;   // V4-Pro：61 层 -> 30 CSA + 31 HCA
    var entry = 64 * 2 + (he - 64) * 1;                          // 混合精度 KV 条目字节数（512 维时 576）
    var rows = [
      ['MHA', '2·H·hd·L', 2 * H * hd * L * bp],
      ['GQA', '2·G·hd·L', 2 * G * hd * L * bp],
      ['MQA', '2·hd·L', 2 * hd * L * bp],
      ['MLA', '(d_c+d_R)·L', (dc + dr) * L * bp],
      ['CSA/HCA 交错（混合精度）', nc + '·(条目+64)/m + ' + nh + '·条目/m\'', nc * (entry + 64) / m + nh * entry / m2]
    ];
    var mx = rows[0][2];
    var h = '<table style="font-size:13px;border-collapse:collapse;width:100%"><tr><th align="left">方法</th><th align="left">每 token 元素数</th><th align="right">每 token</th><th align="right">' + T.toLocaleString() + ' token</th><th style="width:35%">相对 MHA</th></tr>';
    rows.forEach(function (r) {
      var b = r[2], w = Math.max(0.5, 100 * r[2] / mx);
      h += '<tr><td>' + r[0] + '</td><td><code>' + r[1] + '</code></td><td align="right">' + fmt(b) + '</td><td align="right">' + fmt(b * T) +
        '</td><td><div style="background:#d33;height:10px;width:' + w + '%"></div><span style="font-size:11px">' + (100 * r[2] / mx).toFixed(2) + '%</span></td></tr>';
    });
    q('out').innerHTML = h + '</table>';
  }
  root.addEventListener('input', draw);
  draw();
})();
