// 04-prefill-decode.js — prefill / decode 时间线动画（只操作 #pd-timeline）
(function () {
  var root = document.getElementById("pd-timeline");
  if (!root) return;
  var NS = "http://www.w3.org/2000/svg";
  var P = 8, N = 6;            // prompt 8 个 token，生成 6 个
  var W = 640, H = 230;
  var svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H); svg.setAttribute("width", "100%");
  root.appendChild(svg);
  var btn = document.createElement("button"); btn.textContent = "▶ 播放 / 重播"; btn.style.marginTop = "6px";
  root.appendChild(btn);
  function mk(t, a, txt) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; svg.appendChild(e); return e; }
  var cw = 34, x0 = 110;
  function draw(step) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    mk("text", { x: 4, y: 40, "font-size": 13 }, "本步输入");
    mk("text", { x: 4, y: 100, "font-size": 13 }, "KV cache");
    mk("text", { x: 4, y: 160, "font-size": 13 }, "已输出");
    var isPrefill = step === 0;
    // 本步输入
    if (step >= 0) {
      if (isPrefill) for (var i = 0; i < P; i++) mk("rect", { x: x0 + i * cw, y: 22, width: cw - 4, height: 26, fill: "#5b9bd5" });
      else mk("rect", { x: x0 + (P + step - 1) * cw, y: 22, width: cw - 4, height: 26, fill: "#ed7d31" });
    }
    // KV cache
    var cached = step < 0 ? 0 : P + Math.max(0, step);
    if (step > 0) cached = P + step;
    for (var j = 0; j < cached && j < P + N; j++) mk("rect", { x: x0 + j * cw, y: 84, width: cw - 4, height: 26, fill: j < P ? "#9dc3e6" : "#f4b183" });
    // 输出
    var outN = step < 0 ? 0 : step + 1;
    for (var k = 0; k < outN && k < N; k++) mk("rect", { x: x0 + (P + k) * cw, y: 144, width: cw - 4, height: 26, fill: "#70ad47" });
    var msg = step < 0 ? "点击播放" : isPrefill
      ? "prefill：8 个 prompt token 一次并行算完，矩阵乘是 [8, d] × [d, d]，写入 8 条 KV，产出第 1 个 token（TTFT 在这里结束）"
      : "decode 第 " + step + " 步：只输入 1 个新 token，矩阵乘是 [1, d] × [d, d]；读全部权重 + " + (P + step - 1) + " 条旧 KV，追加 1 条";
    var t = mk("text", { x: 4, y: 205, "font-size": 12, fill: "#333" }, msg);
    if (msg.length > 60) { t.textContent = msg.slice(0, 58); mk("text", { x: 4, y: 222, "font-size": 12, fill: "#333" }, msg.slice(58)); }
  }
  var timer = null;
  function play() {
    clearInterval(timer); var s = 0; draw(0);
    timer = setInterval(function () { s++; if (s >= N) { clearInterval(timer); return; } draw(s); }, 1300);
  }
  btn.onclick = play; draw(-1);
})();
