(function () {
  var root = document.getElementById('viz-02-block');
  if (!root) return;
  var presets = {
    'lab': { name: '本篇实验模型', V: 65, T: 128, d: 192, H: 6, L: 4, h: 512, B: 32 },
    'qwen3': { name: 'Qwen3-8B（config.json）', V: 151936, T: 4096, d: 4096, H: 32, L: 36, h: 12288, B: 1 },
    'llama': { name: 'Llama-3.1-8B（config.json）', V: 128256, T: 4096, d: 4096, H: 32, L: 32, h: 14336, B: 1 }
  };
  var cur = 'lab';
  function n(x) { return x.toLocaleString('en-US'); }
  function human(x) { return x >= 1e9 ? (x / 1e9).toFixed(2) + 'B' : x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : n(x); }
  root.innerHTML = '<div style="margin-bottom:6px">配置：<select data-r="sel">' +
    Object.keys(presets).map(function (k) { return '<option value="' + k + '">' + presets[k].name + '</option>'; }).join('') +
    '</select></div><div data-r="svg"></div><div data-r="cnt" style="font-size:13px;color:#444"></div>';
  function render() {
    var p = presets[cur], hd = p.d / p.H;
    var BT = '[' + p.B + ', ' + p.T + ', ';
    var boxes = [
      ['token id', BT.slice(0, -2) + ']', '#eee'],
      ['词嵌入 + 位置', BT + p.d + ']', '#e0f2fe'],
      ['RMSNorm', BT + p.d + ']', '#fef9c3'],
      ['Q,K,V 投影 → 拆头', 'q: [' + p.B + ', ' + p.H + ', ' + p.T + ', ' + hd + ']', '#dbeafe'],
      ['因果注意力', '分数 [' + p.B + ', ' + p.H + ', ' + p.T + ', ' + p.T + ']', '#dbeafe'],
      ['合头 + 输出投影', BT + p.d + ']　＋残差', '#dbeafe'],
      ['RMSNorm', BT + p.d + ']', '#fef9c3'],
      ['SwiGLU MLP', '中间 ' + BT + p.h + ']', '#dcfce7'],
      ['输出 [B,T,d]', BT + p.d + ']　＋残差', '#dcfce7'],
      ['最终 RMSNorm → 输出头', 'logits ' + BT + p.V + ']', '#fce7f3']
    ];
    var W = 560, bh = 34, gap = 12, y0 = 10, s = '';
    boxes.forEach(function (b, i) {
      var y = y0 + i * (bh + gap);
      s += '<rect x="20" y="' + y + '" width="300" height="' + bh + '" rx="6" fill="' + b[2] + '" stroke="#999"/>';
      s += '<text x="30" y="' + (y + 21) + '" font-size="13">' + b[0] + '</text>';
      s += '<text x="335" y="' + (y + 21) + '" font-size="12" fill="#333">' + b[1] + '</text>';
      if (i < boxes.length - 1) s += '<line x1="170" y1="' + (y + bh) + '" x2="170" y2="' + (y + bh + gap) + '" stroke="#666" marker-end="url(#a02)"/>';
    });
    var yTop = y0 + 2 * (bh + gap), yEnd = y0 + 8 * (bh + gap) + bh;
    s += '<rect x="8" y="' + (yTop - 5) + '" width="320" height="' + (yEnd - yTop + 10) + '" fill="none" stroke="#2563eb" stroke-dasharray="5,4"/>';
    s += '<text x="12" y="' + (yEnd + 18) + '" font-size="12" fill="#2563eb">× L = ' + p.L + ' 层（每层一个 Transformer block）</text>';
    var H = y0 + boxes.length * (bh + gap) + 20;
    root.querySelector('[data-r=svg]').innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;max-width:640px;font-family:sans-serif"><defs><marker id="a02" markerWidth="8" markerHeight="8" refX="4" refY="6" orient="auto"><path d="M0,0 L8,0 L4,6 z" fill="#666"/></marker></defs>' + s + '</svg>';
    var attn = 4 * p.d * p.d, mlp = 3 * p.d * p.h, emb = p.V * p.d, pos = cur === 'lab' ? p.T * p.d : 0;
    if (cur !== 'lab') attn = p.d * p.d * 2 + 2 * p.d * (8 * hd); // GQA：8 个 KV 头
    var tot = emb + pos + p.L * (attn + mlp + 2 * p.d) + p.d + p.d * p.V;
    root.querySelector('[data-r=cnt]').innerHTML = '每层注意力 ' + human(attn) + '，每层 MLP ' + human(mlp) + '，嵌入 ' + human(emb) + '，输出头 ' + human(p.d * p.V) +
      '；总计 ≈ <b>' + human(tot) + '</b>' + (cur === 'lab' ? '（代码实测 1,820,736）' : '（K/V 用 8 个头，即 GQA，见第 11 篇；忽略 q/k-norm 等小参数）');
  }
  root.querySelector('[data-r=sel]').addEventListener('change', function (e) { cur = e.target.value; render(); });
  render();
})();
