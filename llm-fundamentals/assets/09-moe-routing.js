// 09-mixture-of-experts 交互图：token 路由到专家的动画 + 负载条。纯原生 JS + SVG。
(function () {
  var root = document.getElementById("viz-09-routing");
  if (!root) return;
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, a, t) { var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; return e; }
  var E = 8, K = 2, T = 32, cf = 1.25;
  var st = { mode: "none", bias: new Array(E).fill(0), step: 0 };
  // 固定的"偏好"：每个专家的基础分数偏移，模拟一个没均衡的路由器
  var pref = [1.2, 0.9, 0.3, 0.1, 0, -0.2, -0.4, -0.6];
  var seed = 7; function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }

  var ctl = document.createElement("div"); ctl.style.lineHeight = "2";
  var info = document.createElement("div"); info.style.fontSize = "14px";
  var holder = document.createElement("div");
  root.appendChild(ctl); root.appendChild(info); root.appendChild(holder);
  var sel = document.createElement("select");
  [["none", "不做均衡"], ["bias", "无辅助损失偏置（每批调 b_i）"]].forEach(function (o) { var op = document.createElement("option"); op.value = o[0]; op.textContent = o[1]; sel.appendChild(op); });
  sel.onchange = function () { st.mode = sel.value; st.bias.fill(0); st.step = 0; };
  var lab = document.createElement("label"); lab.textContent = "策略 "; lab.appendChild(sel); ctl.appendChild(lab);
  var kSel = document.createElement("select");
  [1, 2, 4].forEach(function (k) { var op = document.createElement("option"); op.value = k; op.textContent = "top-" + k; if (k === K) op.selected = true; kSel.appendChild(op); });
  kSel.onchange = function () { K = +kSel.value; };
  var l2 = document.createElement("label"); l2.style.marginLeft = "12px"; l2.textContent = "每 token 选 "; l2.appendChild(kSel); ctl.appendChild(l2);

  var batch = null, phase = 0;
  function newBatch() {
    var toks = [];
    for (var t = 0; t < T; t++) {
      var s = [];
      for (var e = 0; e < E; e++) s.push(1 / (1 + Math.exp(-(pref[e] + (rnd() - 0.5) * 2.4))));  // sigmoid 亲和度
      var order = s.map(function (v, i) { return i; }).sort(function (a, b) { return (s[b] + st.bias[b]) - (s[a] + st.bias[a]); });
      toks.push({ s: s, sel: order.slice(0, K) });
    }
    var load = new Array(E).fill(0);
    toks.forEach(function (tk) { tk.sel.forEach(function (e) { load[e]++; }); });
    return { toks: toks, load: load };
  }
  function draw() {
    var W = 640, H = 300, tx = 30, ex = 420;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: "100%" });
    var cap = Math.floor(cf * T * K / E), maxL = 0;
    batch.load.forEach(function (v) { maxL = Math.max(maxL, v); });
    svg.appendChild(el("text", { x: tx, y: 14, "font-size": 11 }, T + " 个 token"));
    svg.appendChild(el("text", { x: ex, y: 14, "font-size": 11 }, E + " 个专家（负载条，红线 = 容量 " + cap + "）"));
    var frac = Math.min(1, phase / 30);
    batch.toks.forEach(function (tk, t) {
      var y = 24 + t * ((H - 34) / T);
      svg.appendChild(el("circle", { cx: tx + 6, cy: y + 3, r: 3.5, fill: "#90a4ae" }));
      tk.sel.forEach(function (e) {
        var ey = 30 + e * ((H - 40) / E) + 10;
        var x2 = tx + 6 + (ex - tx - 6) * frac, y2 = y + 3 + (ey - y - 3) * frac;
        svg.appendChild(el("line", { x1: tx + 6, y1: y + 3, x2: x2, y2: y2, stroke: "hsl(" + (e * 45) + ",60%,55%)", "stroke-opacity": 0.45 }));
      });
    });
    for (var e = 0; e < E; e++) {
      var y = 30 + e * ((H - 40) / E), bw = 180, l = batch.load[e] * frac;
      var scale = bw / Math.max(cap * 2, maxL);
      svg.appendChild(el("rect", { x: ex, y: y, width: bw, height: 20, fill: "#f0f0f0" }));
      svg.appendChild(el("rect", { x: ex, y: y, width: Math.min(l, cap) * scale, height: 20, fill: "hsl(" + (e * 45) + ",60%,60%)" }));
      if (l > cap) svg.appendChild(el("rect", { x: ex + cap * scale, y: y, width: (l - cap) * scale, height: 20, fill: "#e57373" }));
      svg.appendChild(el("line", { x1: ex + cap * scale, y1: y - 2, x2: ex + cap * scale, y2: y + 22, stroke: "#c62828", "stroke-width": 1.5 }));
      svg.appendChild(el("text", { x: ex - 4, y: y + 14, "text-anchor": "end", "font-size": 10 }, "E" + e + " b=" + st.bias[e].toFixed(2)));
      svg.appendChild(el("text", { x: ex + bw + 4, y: y + 14, "font-size": 10 }, Math.round(l)));
    }
    holder.innerHTML = ""; holder.appendChild(svg);
    var over = 0; batch.load.forEach(function (v) { over += Math.max(0, v - cap); });
    info.innerHTML = "第 " + st.step + " 批：最大负载 / 平均负载 = <b>" + (maxL / (T * K / E)).toFixed(2) + "</b>，超过容量被丢弃的分配 " + over + " / " + T * K +
      "。" + (st.mode === "bias" ? "每批结束后，过载专家 b 减 0.05，欠载专家 b 加 0.05；b 只影响选谁，不改门控权重。" : "");
  }
  function tick() {
    phase++;
    if (!batch || phase > 45) {
      if (batch && st.mode === "bias") {
        var mean = T * K / E;
        batch.load.forEach(function (v, e) { st.bias[e] += v > mean ? -0.05 : (v < mean ? 0.05 : 0); });
      }
      batch = newBatch(); phase = 0; st.step++;
    }
    draw();
  }
  setInterval(tick, 50);
})();
