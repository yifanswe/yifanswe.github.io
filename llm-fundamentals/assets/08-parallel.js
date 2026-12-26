// 08-distributed-training 交互图：并行布局可视化 + 流水线气泡动画。纯原生 JS + SVG。
(function () {
  function el(tag, attrs, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function select(label, opts, val, onchange) {
    var w = document.createElement("label");
    w.style.marginRight = "12px"; w.style.whiteSpace = "nowrap";
    w.textContent = label + " ";
    var s = document.createElement("select");
    opts.forEach(function (o) { var op = document.createElement("option"); op.value = o; op.textContent = o; if (o == val) op.selected = true; s.appendChild(op); });
    s.onchange = function () { onchange(+s.value); };
    w.appendChild(s); return w;
  }

  // ---------------- 1. 并行布局 ----------------
  var root = document.getElementById("viz-08-layout");
  if (root) {
    var st = { dp: 4, tp: 8, pp: 2, P: 70, L: 80, zero: 1 };
    var ctl = document.createElement("div"); ctl.style.marginBottom = "8px"; ctl.style.lineHeight = "2";
    var info = document.createElement("div"); info.style.fontSize = "14px"; info.style.margin = "6px 0";
    var holder = document.createElement("div");
    root.appendChild(ctl); root.appendChild(info); root.appendChild(holder);
    ctl.appendChild(select("DP", [1, 2, 4, 8, 16], st.dp, function (v) { st.dp = v; draw(); }));
    ctl.appendChild(select("TP", [1, 2, 4, 8], st.tp, function (v) { st.tp = v; draw(); }));
    ctl.appendChild(select("PP", [1, 2, 4, 8], st.pp, function (v) { st.pp = v; draw(); }));
    ctl.appendChild(select("模型(十亿参数)", [7, 13, 70, 405], st.P, function (v) { st.P = v; st.L = { 7: 32, 13: 40, 70: 80, 405: 126 }[v]; draw(); }));
    ctl.appendChild(select("ZeRO", [0, 1, 2, 3], st.zero, function (v) { st.zero = v; draw(); }));

    function draw() {
      var N = st.dp * st.tp * st.pp, gpn = 8;
      var shard = st.P / (st.tp * st.pp); // 每卡模型切片（十亿参数）
      var p = 2 * shard, g = 2 * shard, o = 12 * shard;
      if (st.zero >= 1) o /= st.dp; if (st.zero >= 2) g /= st.dp; if (st.zero >= 3) p /= st.dp;
      var mem = p + g + o;
      var tpCross = st.tp > gpn;
      info.innerHTML = "共 <b>" + N + "</b> 张 GPU（每节点 8 张，" + Math.ceil(N / gpn) + " 个节点）。每卡持有 " +
        (st.L / st.pp).toFixed(1) + " 层 × 1/" + st.tp + " 宽度 = " + shard.toFixed(2) + "B 参数；模型状态约 <b>" +
        mem.toFixed(1) + " GB</b>（bf16 参数 " + p.toFixed(1) + " + bf16 梯度 " + g.toFixed(1) + " + fp32 Adam " + o.toFixed(1) + "，不含激活）" +
        (mem > 80 ? " <span style='color:#c0392b'>超过 80GB</span>" : " <span style='color:#27ae60'>可放进 80GB</span>") +
        (st.tp * st.pp > 1 && st.tp > 1 && (gpn % st.tp) ? "" : "");
      holder.innerHTML = "";
      var cols = st.tp * st.pp, rows = st.dp;
      // 窄屏自适应：格子太窄时减少格内文字，阶段标题缩写，右侧留白防裁切
      var W = Math.max(300, holder.clientWidth || 640), cw = Math.min(70, (W - 68) / cols);
      var lvl = cw >= 52 ? 3 : (cw >= 28 ? 1 : 0);
      var ch = lvl === 3 ? 46 : (lvl === 1 ? 28 : 18);
      var svg = el("svg", { viewBox: "0 0 " + (68 + cols * cw) + " " + (30 + rows * (ch + 6)), width: "100%" });
      var colors = ["#e3f2fd", "#fce4ec", "#e8f5e9", "#fff3e0", "#ede7f6", "#e0f7fa", "#f9fbe7", "#efebe9"];
      for (var pp = 0; pp < st.pp; pp++) {
        var sw = st.tp * cw, lab = null;
        if (sw >= 140) lab = "PP 阶段 " + pp + "（层 " + Math.round(pp * st.L / st.pp) + "–" + (Math.round((pp + 1) * st.L / st.pp) - 1) + "）";
        else if (sw >= 30) lab = "PP" + pp;
        if (lab) svg.appendChild(el("text", { x: 60 + (pp * st.tp + st.tp / 2) * cw, y: 14, "text-anchor": "middle", "font-size": 11 }, lab));
      }
      for (var d = 0; d < rows; d++) {
        svg.appendChild(el("text", { x: 2, y: 24 + d * (ch + 6) + ch / 2 + 4, "font-size": 11 }, "DP 副本 " + d));
        for (var c = 0; c < cols; c++) {
          var ppi = Math.floor(c / st.tp), tpi = c % st.tp;
          var rank = d * cols + c;
          var x = 60 + c * cw, y = 22 + d * (ch + 6);
          svg.appendChild(el("rect", { x: x + 1, y: y, width: Math.max(1, cw - 2), height: ch, rx: Math.min(4, cw / 4), fill: colors[ppi % 8], stroke: Math.floor(rank / gpn) % 2 ? "#555" : "#999", "stroke-width": 1 }));
          if (lvl === 3) {
            svg.appendChild(el("text", { x: x + cw / 2, y: y + 15, "text-anchor": "middle", "font-size": 10 }, "GPU" + rank));
            svg.appendChild(el("text", { x: x + cw / 2, y: y + 29, "text-anchor": "middle", "font-size": 9 }, "TP " + tpi + "/" + st.tp));
            svg.appendChild(el("text", { x: x + cw / 2, y: y + 41, "text-anchor": "middle", "font-size": 9 }, "节点" + Math.floor(rank / gpn)));
          } else if (lvl === 1) {
            svg.appendChild(el("text", { x: x + cw / 2, y: y + 18, "text-anchor": "middle", "font-size": 9 }, String(rank)));
          }
        }
      }
      holder.appendChild(svg);
      var note = document.createElement("div"); note.style.fontSize = "13px"; note.style.color = "#555";
      note.textContent = (lvl < 3 ? "（屏幕较窄，格内只显示 GPU 编号或不显示；加宽窗口可看到 TP 序号和节点号。）" : "") + "同一行同一 PP 阶段的格子组成一个 TP 组（每层做 all-reduce，应在节点内）；同一列的格子组成 DP 组（每步同步梯度）；相邻 PP 阶段之间只传激活。" +
        (st.tp > 1 && (rank0Cross()) ? " 注意：当前 TP 组跨了节点，TP 通信会走 InfiniBand，通常要避免。" : "");
      holder.appendChild(note);
      function rank0Cross() { return st.tp > gpn; }
    }
    draw();
    window.addEventListener("resize", draw);
  }

  // ---------------- 2. 流水线气泡动画 ----------------
  var r2 = document.getElementById("viz-08-bubble");
  if (r2) {
    var s2 = { p: 4, m: 8, sched: "1F1B", t: 0 };
    var c2 = document.createElement("div"); c2.style.lineHeight = "2";
    var i2 = document.createElement("div"); i2.style.fontSize = "14px";
    var h2 = document.createElement("div");
    r2.appendChild(c2); r2.appendChild(i2); r2.appendChild(h2);
    c2.appendChild(select("阶段数 p", [2, 4, 8], s2.p, function (v) { s2.p = v; build(); }));
    c2.appendChild(select("微批数 m", [1, 2, 4, 8, 16, 32], s2.m, function (v) { s2.m = v; build(); }));
    var sch = document.createElement("label"); sch.textContent = "调度 ";
    var ss = document.createElement("select");
    ["GPipe", "1F1B"].forEach(function (o) { var op = document.createElement("option"); op.value = o; op.textContent = o === "GPipe" ? "GPipe（全前向再全反向）" : "1F1B"; if (o === s2.sched) op.selected = true; ss.appendChild(op); });
    ss.onchange = function () { s2.sched = ss.value; build(); };
    sch.appendChild(ss); c2.appendChild(sch);
    var btn = document.createElement("button"); btn.textContent = "重放"; btn.style.marginLeft = "10px"; btn.onclick = function () { s2.t = 0; };
    c2.appendChild(btn);
    var ops = [], T = 0, timer = null;

    // 前向 1 个时间单位，反向 2 个时间单位（常见近似 t_b≈2t_f）
    function simulate() {
      var p = s2.p, m = s2.m, F = 1, B = 2;
      var queues = [];
      for (var i = 0; i < p; i++) {
        var q = [];
        if (s2.sched === "GPipe") {
          for (var j = 0; j < m; j++) q.push(["F", j]);
          for (j = 0; j < m; j++) q.push(["B", j]);
        } else {
          var warm = Math.min(p - i - 1, m), f = 0, b = 0;
          for (j = 0; j < warm; j++) q.push(["F", f++]);
          while (f < m) { q.push(["F", f++]); q.push(["B", b++]); }
          while (b < m) q.push(["B", b++]);
        }
        queues.push(q);
      }
      var fdone = {}, bdone = {}, free = new Array(p).fill(0), ptr = new Array(p).fill(0), out = [];
      var progress = true;
      while (progress) {
        progress = false;
        for (i = 0; i < p; i++) {
          if (ptr[i] >= queues[i].length) continue;
          var o = queues[i][ptr[i]], ready;
          if (o[0] === "F") ready = i === 0 ? 0 : fdone[(i - 1) + "_" + o[1]];
          else ready = i === p - 1 ? fdone[i + "_" + o[1]] : bdone[(i + 1) + "_" + o[1]];
          if (ready === undefined) continue;
          var st = Math.max(ready, free[i]), d = o[0] === "F" ? F : B;
          out.push({ s: i, k: o[0], mb: o[1], t0: st, t1: st + d });
          free[i] = st + d; (o[0] === "F" ? fdone : bdone)[i + "_" + o[1]] = st + d;
          ptr[i]++; progress = true;
        }
      }
      return out;
    }
    function build() {
      ops = simulate(); T = 0; ops.forEach(function (o) { T = Math.max(T, o.t1); });
      s2.t = 0;
      var ideal = s2.m * 3, bub = (T - ideal) / T;
      i2.innerHTML = "总时长 " + T + " 单位（前向 1、反向 2），每阶段实际计算 " + ideal + " 单位；气泡占比 <b>" + (bub * 100).toFixed(1) +
        "%</b>，公式 (p−1)/(m+p−1) = " + ((s2.p - 1) / (s2.m + s2.p - 1) * 100).toFixed(1) + "%。" +
        (s2.sched === "1F1B" ? " 1F1B 每阶段最多同时保存 " + Math.min(s2.p, s2.m) + " 个微批的激活（GPipe 为 " + s2.m + " 个）。" : " GPipe 最后一个前向结束前每阶段要保存全部 " + s2.m + " 个微批的激活。");
      if (!timer) timer = setInterval(frame, 60);
    }
    function frame() {
      s2.t = Math.min(T, s2.t + T / 80);
      var W = 640, lw = 52, uw = (W - lw - 6) / T, rh = 26;
      var svg = el("svg", { viewBox: "0 0 " + W + " " + (s2.p * (rh + 4) + 24), width: "100%" });
      for (var i = 0; i < s2.p; i++) {
        svg.appendChild(el("text", { x: 2, y: i * (rh + 4) + 18, "font-size": 11 }, "阶段" + i));
        svg.appendChild(el("rect", { x: lw, y: i * (rh + 4) + 2, width: T * uw, height: rh, fill: "#eee" }));
      }
      ops.forEach(function (o) {
        if (o.t0 >= s2.t) return;
        var w = (Math.min(o.t1, s2.t) - o.t0) * uw;
        svg.appendChild(el("rect", { x: lw + o.t0 * uw, y: o.s * (rh + 4) + 2, width: w, height: rh, fill: o.k === "F" ? "#64b5f6" : "#81c784", stroke: "#fff" }));
        if (w > 12 && o.t1 <= s2.t) svg.appendChild(el("text", { x: lw + (o.t0 + (o.t1 - o.t0) / 2) * uw, y: o.s * (rh + 4) + 19, "text-anchor": "middle", "font-size": 10 }, o.k + o.mb));
      });
      svg.appendChild(el("text", { x: lw, y: s2.p * (rh + 4) + 18, "font-size": 11 }, "蓝 = 前向 F，绿 = 反向 B，灰 = 气泡（空闲）"));
      h2.innerHTML = ""; h2.appendChild(svg);
    }
    build();
  }
})();
