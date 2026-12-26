// 05-roofline-explorer.js — 交互 roofline（只操作 #roofline-explorer）
(function () {
  var root = document.getElementById("roofline-explorer");
  if (!root) return;
  // 峰值：NVIDIA 官方规格（稠密值 = 稀疏标称的一半）；M1 为本文 05_roofline.py 实测
  var HW = {
    "H100 SXM（BF16 稠密 989 TFLOPS，3.35 TB/s）": { F: 989e12, BW: 3.35e12 },
    "B200（BF16 稠密约 2250 TFLOPS，8 TB/s，按 DGX B200 规格折算）": { F: 2250e12, BW: 8e12 },
    "Apple M1（实测 FP16 2.34 TFLOPS，60.4 GB/s）": { F: 2.34e12, BW: 60.4e9 }
  };
  // 运算：返回 [FLOPs, bytes]，bf16 = 2 字节；d=4096, f=12288（Qwen3-8B 的 hidden / intermediate）
  var OPS = {
    "decode：线性层 x[B,4096]·W[4096,12288]": function (B) { var d = 4096, f = 12288; return [2 * B * d * f, 2 * (B * d + d * f + B * f)]; },
    "decode：注意力读 KV（每序列 4096 token，GQA 32/8 头）": function (B) { var s = 4096, h = 32, kvh = 8, hd = 128; return [B * 4 * h * s * hd, B * 2 * 2 * kvh * s * hd]; },
    "prefill：线性层，B 个请求 × 1024 token": function (B) { var d = 4096, f = 12288, T = 1024 * B; return [2 * T * d * f, 2 * (T * d + d * f + T * f)]; },
    "逐元素加法 y = x + 1（[B×4096]）": function (B) { var n = B * 4096; return [n, 4 * n]; }
  };
  var NS = "http://www.w3.org/2000/svg";
  function el(t, a, h) { var e = document.createElement(t); for (var k in a) e.setAttribute(k, a[k]); if (h != null) e.innerHTML = h; return e; }
  function sel(o) { var s = el("select", { style: "max-width:100%" }); Object.keys(o).forEach(function (k) { s.appendChild(el("option", { value: k }, k)); }); return s; }
  var hs = sel(HW), os = sel(OPS), bs = el("input", { type: "range", min: 0, max: 10, value: 0, style: "width:100%" });
  var bl = el("span");
  var form = el("div", { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px" });
  var l3 = el("label", { style: "font-size:14px" }, "批大小 B = "); l3.appendChild(bl); l3.appendChild(bs);
  [hs, os, l3].forEach(function (x) { form.appendChild(x); });
  root.appendChild(form);
  var W = 640, H = 340, L = 60, R = 20, T = 20, Bm = 46;
  var svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", "0 0 " + W + " " + H); svg.setAttribute("width", "100%");
  root.appendChild(svg);
  var info = el("div", { style: "font-size:14px;line-height:1.6;margin-top:4px" }); root.appendChild(info);
  var xmin = -1, xmax = 4, ymin, ymax;
  function X(ai) { return L + (Math.log10(ai) - xmin) / (xmax - xmin) * (W - L - R); }
  function Y(f) { return H - Bm - (Math.log10(f) - ymin) / (ymax - ymin) * (H - T - Bm); }
  function mk(t, a, txt) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.appendChild(e); return e; }
  function fmtF(f) { return f >= 1e15 ? (f / 1e15).toFixed(2) + " PFLOPS" : f >= 1e12 ? (f / 1e12).toFixed(2) + " TFLOPS" : (f / 1e9).toFixed(1) + " GFLOPS"; }
  function update() {
    var hw = HW[hs.value], B = Math.pow(2, +bs.value); bl.textContent = B;
    var fb = OPS[os.value](B), ai = fb[0] / fb[1];
    ymax = Math.ceil(Math.log10(hw.F)) + 0.2; ymin = ymax - 5.2;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    for (var e = xmin; e <= xmax; e++) { mk("line", { x1: X(Math.pow(10, e)), x2: X(Math.pow(10, e)), y1: T, y2: H - Bm, stroke: "#eee" }); mk("text", { x: X(Math.pow(10, e)) - 10, y: H - Bm + 16, "font-size": 11 }, "1e" + e); }
    for (var g = Math.ceil(ymin); g <= ymax; g++) { mk("line", { x1: L, x2: W - R, y1: Y(Math.pow(10, g)), y2: Y(Math.pow(10, g)), stroke: "#eee" }); mk("text", { x: 4, y: Y(Math.pow(10, g)) + 4, "font-size": 11 }, "1e" + g); }
    mk("text", { x: W / 2 - 80, y: H - 8, "font-size": 12 }, "算术强度 FLOP/byte（对数）");
    mk("text", { x: 4, y: 12, "font-size": 12 }, "可达 FLOP/s（对数）");
    var ridge = hw.F / hw.BW, pts = [];
    [Math.pow(10, xmin), ridge, Math.pow(10, xmax)].forEach(function (a) { pts.push(X(a) + "," + Y(Math.min(hw.F, a * hw.BW))); });
    mk("polyline", { points: pts.join(" "), fill: "none", stroke: "#222", "stroke-width": 2.5 });
    mk("line", { x1: X(ridge), x2: X(ridge), y1: T, y2: H - Bm, stroke: "#999", "stroke-dasharray": "4 3" });
    mk("text", { x: X(ridge) + 4, y: H - Bm - 6, "font-size": 11, fill: "#666" }, "拐点 " + ridge.toFixed(0));
    var att = Math.min(hw.F, ai * hw.BW);
    var aiC = Math.min(Math.max(ai, Math.pow(10, xmin)), Math.pow(10, xmax));
    mk("circle", { cx: X(aiC), cy: Y(att), r: 7, fill: ai < ridge ? "#d9534f" : "#2e8b57" });
    var tMath = fb[0] / hw.F, tMem = fb[1] / hw.BW;
    info.innerHTML = "FLOPs = " + fb[0].toExponential(2) + "，字节 = " + fb[1].toExponential(2) + "，强度 = <b>" + ai.toFixed(1) + "</b> FLOP/B；硬件拐点 = " + ridge.toFixed(0) +
      "<br>T_math = " + (tMath * 1e6).toFixed(2) + " µs，T_mem = " + (tMem * 1e6).toFixed(2) + " µs → <b>" + (ai < ridge ? "带宽受限" : "算力受限") + "</b>，上限 " + fmtF(att) + "（峰值的 " + (att / hw.F * 100).toFixed(1) + "%）";
  }
  [hs, os, bs].forEach(function (x) { x.addEventListener("input", update); });
  update();
})();
