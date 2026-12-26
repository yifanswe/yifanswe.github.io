// 04-kv-calculator.js — KV cache 内存计算器（只操作 #kv-calc）
(function () {
  var root = document.getElementById("kv-calc");
  if (!root) return;
  // 参数均来自各模型 Hugging Face config.json（2026-12 核对）
  var MODELS = {
    "Qwen3-8B（稠密，GQA）": { full: 36, kvh: 8, hd: 128, note: "36 层全注意力，8 个 KV 头 × 128 维" },
    "Qwen4-35B-A3B（3:1 混合）": { full: 10, kvh: 2, hd: 256, extraPerTok: 10 * 128 / 4 * 1, stateBytes: 30 * 32 * 128 * 128 * 4,
      note: "40 层中只有 10 层 QSA 有 KV（2 头 × 256 维）；30 层 Gated DeltaNet 每序列固定状态 30×32×128×128×FP32 = 60 MiB；索引器 key 每 4 token 一条 128 维（FP8）" },
    "教学模型 04_kv_cache.py": { full: 8, kvh: 2, hd: 64, note: "8 层，2 个 KV 头 × 64 维" }
  };
  var DT = { "BF16 / FP16（2 字节）": 2, "FP8（1 字节）": 1, "NVFP4（约 0.5 字节 + 缩放因子）": 0.5625 };
  function el(t, a, h) { var e = document.createElement(t); for (var k in a) e.setAttribute(k, a[k]); if (h != null) e.innerHTML = h; return e; }
  function sel(opts) { var s = el("select", { style: "max-width:100%" }); Object.keys(opts).forEach(function (k) { s.appendChild(el("option", { value: k }, k)); }); return s; }
  function fmt(b) { var u = ["B", "KiB", "MiB", "GiB", "TiB"], i = 0; while (b >= 1024 && i < 4) { b /= 1024; i++; } return b.toFixed(b < 10 ? 2 : 1) + " " + u[i]; }
  var mSel = sel(MODELS), dSel = sel(DT);
  var seq = el("input", { type: "range", min: 10, max: 20, step: 1, value: 15, style: "width:100%" });
  var bat = el("input", { type: "range", min: 0, max: 8, step: 1, value: 4, style: "width:100%" });
  var form = el("div", { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin-bottom:8px" });
  var lab = function (t, c) { var d = el("label", { style: "display:block;font-size:14px" }, t + "<br>"); d.appendChild(c); return d; };
  var seqLab = el("span"), batLab = el("span");
  var l1 = lab("模型", mSel), l2 = lab("KV 精度", dSel), l3 = lab("序列长度 ", seq), l4 = lab("并发序列数 batch ", bat);
  l3.insertBefore(seqLab, seq); l4.insertBefore(batLab, bat);
  [l1, l2, l3, l4].forEach(function (x) { form.appendChild(x); });
  var out = el("div", { style: "font-size:14px;line-height:1.7" });
  var bar = el("div", { style: "position:relative;height:26px;background:#eee;border-radius:4px;overflow:hidden;margin-top:6px" });
  var fill = el("div", { style: "height:100%;background:#d9534f;width:0" }); bar.appendChild(fill);
  var barLab = el("div", { style: "position:absolute;left:6px;top:3px;font-size:13px;color:#111" }); bar.appendChild(barLab);
  root.appendChild(form); root.appendChild(out); root.appendChild(bar);
  function update() {
    var m = MODELS[mSel.value], db = DT[dSel.value];
    var S = Math.pow(2, +seq.value), B = Math.pow(2, +bat.value);
    seqLab.textContent = S.toLocaleString() + " token"; batLab.textContent = B;
    var perTok = m.full * 2 * m.kvh * m.hd * db + (m.extraPerTok || 0);
    var state = m.stateBytes || 0;
    var total = (perTok * S + state) * B;
    var budget = 80 * 1e9 - 0; // H100 80 GB，未扣权重
    out.innerHTML = "<b>每 token：</b>" + m.full + " 层 × 2(K,V) × " + m.kvh + " 头 × " + m.hd + " 维 × " + db + " 字节" +
      (m.extraPerTok ? " + 索引器 " + m.extraPerTok + " 字节" : "") + " = <b>" + fmt(perTok) + "</b><br>" +
      (state ? "<b>每序列固定状态：</b>" + fmt(state) + "（与长度无关）<br>" : "") +
      "<b>总计：</b>(" + fmt(perTok) + " × " + S.toLocaleString() + (state ? " + " + fmt(state) : "") + ") × " + B + " = <b>" + fmt(total) + "</b>" +
      "<br><span style='color:#666'>" + m.note + "</span>";
    var pct = total / budget * 100;
    fill.style.width = Math.min(100, pct) + "%";
    barLab.textContent = "占一张 80 GB H100 显存的 " + pct.toFixed(1) + "%（未计权重）";
  }
  [mSel, dSel, seq, bat].forEach(function (x) { x.addEventListener("input", update); });
  update();
})();
