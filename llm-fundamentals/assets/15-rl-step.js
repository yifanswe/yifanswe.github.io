// 15-post-training-rl 交互图：
//  (1) viz-15-timeline：一次 RL 步骤（rollout → 奖励 → 训练 → 权重同步）在不同部署方式下的时间线与 GPU 利用率
//  (2) viz-15-adv：GRPO 组内优势计算器（含 GRPO 回答内平均 vs DAPO token 级平均的每 token 权重）
// 纯原生 JS + SVG，无外部依赖。
(function () {
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, a, t) { var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; return e; }
  function h(tag, txt, style) { var e = document.createElement(tag); if (txt !== undefined) e.textContent = txt; if (style) e.style.cssText = style; return e; }

  // ======================= (1) 时间线 =======================
  (function () {
    var root = document.getElementById("viz-15-timeline");
    if (!root) return;
    var ctl = h("div", undefined, "line-height:2.2;font-size:14px");
    var info = h("div", undefined, "font-size:14px;margin:4px 0");
    var holder = h("div");
    root.appendChild(ctl); root.appendChild(holder); root.appendChild(info);

    var st = { mode: "coloc", sigma: 0.8, kRoll: 4, cap: 0.5, t: 0, playing: true };
    var modes = [["coloc", "共置·同步（8 卡轮流做推理和训练）"], ["disagg", "分离·同步（推理卡 / 训练卡各一组）"],
                 ["async", "分离·异步（槽位持续补新 prompt，权重落后 1 个版本）"], ["partial", "共置·同步 + partial rollout（按 token 预算截断，下轮续写）"]];
    var sel = h("select", undefined, "max-width:100%"); modes.forEach(function (m) { var o = h("option", m[1]); o.value = m[0]; sel.appendChild(o); });
    sel.onchange = function () { st.mode = sel.value; st.t = 0; build(); };
    var l1 = h("label", "部署方式 "); l1.appendChild(sel); ctl.appendChild(l1); ctl.appendChild(h("br"));
    function slider(label, min, max, step, key, fmt) {
      var lab = h("label", label + " ", "margin-right:14px"); var s = h("input"); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = st[key];
      var v = h("span", fmt(st[key])); s.oninput = function () { st[key] = +s.value; v.textContent = fmt(st[key]); st.t = 0; build(); };
      lab.appendChild(s); lab.appendChild(v); ctl.appendChild(lab);
    }
    slider("长尾程度 σ", 0.2, 1.4, 0.1, "sigma", function (x) { return x.toFixed(1); });
    slider("分离时推理卡数", 2, 6, 1, "kRoll", function (x) { return x + " / 8"; });
    slider("partial 预算（占最长回答比例）", 0.2, 0.9, 0.05, "cap", function (x) { return Math.round(x * 100) + "%"; });
    var btn = h("button", "暂停", "margin-left:8px"); btn.onclick = function () { st.playing = !st.playing; btn.textContent = st.playing ? "暂停" : "播放"; }; ctl.appendChild(btn);

    // ---- 简化的时间模型（单位：任意时间单位） ----
    // 一步 64 条回答，长度 ~ 对数正态；decode 每 token 耗时 1/8（8 卡），推理卡少时每卡 batch 更大，单 token 延迟按 1+0.25*(8/k-1) 增长；
    // 训练耗时 ∝ 总 token / 训练卡数；奖励（CPU 校验器）固定 6；权重同步固定 4。
    var N = 64, ITER = 4;
    function lengths(seed) {
      var s = seed, out = [];
      function r() { s = (s * 16807) % 2147483647; return s / 2147483647; }
      for (var i = 0; i < N; i++) { var u1 = r(), u2 = r(); var z = Math.sqrt(-2 * Math.log(u1 + 1e-9)) * Math.cos(2 * Math.PI * u2); out.push(Math.max(20, 400 * Math.exp(st.sigma * z - st.sigma * st.sigma / 2))); }
      return out;
    }
    var REW = 6, SYNC = 4;
    function decodeLat(k) { return (1 / 8) * (1 + 0.25 * (8 / k - 1)) * 0.2; }
    function trainTime(tokens, k) { return tokens / k * 0.004; }

    var lanes, tEnd, summary;
    function build() {
      lanes = []; summary = "";
      var it, L, maxL, sum, i;
      if (st.mode === "coloc" || st.mode === "partial") {
        var lane = { name: "8 卡（推理与训练共置）", blocks: [] }; lanes.push(lane);
        var t = 0, busy = 0, carry = [];
        for (it = 0; it < ITER; it++) {
          L = lengths(11 + it * 7);
          if (st.mode === "partial") {
            // 续写上一轮未完成的部分
            L = carry.concat(L.slice(0, N - carry.length)); maxL = 0;
            var full = lengths(11 + it * 7); var ref = Math.max.apply(null, full);
            var cap = st.cap * ref; carry = [];
            var done = L.map(function (x) { if (x > cap) { carry.push(x - cap); return cap; } return x; });
            L = done;
          }
          maxL = Math.max.apply(null, L); sum = L.reduce(function (a, b) { return a + b; }, 0);
          var dl = decodeLat(8), R = maxL * dl;
          lane.blocks.push({ k: "roll", t0: t, t1: t + R, L: L.slice(), dl: dl }); busy += sum * dl / N * 1; t += R;
          lane.blocks.push({ k: "rew", t0: t, t1: t + REW }); t += REW;
          var T = trainTime(sum, 8); lane.blocks.push({ k: "train", t0: t, t1: t + T }); busy += T; t += T;
          lane.blocks.push({ k: "sync", t0: t, t1: t + SYNC }); t += SYNC;
        }
        tEnd = t;
        summary = "8 卡平均利用率 ≈ <b>" + Math.round(busy / t * 100) + "%</b>；" + ITER + " 步总耗时 " + t.toFixed(0) +
          "；数据全部 on-policy" + (st.mode === "partial" ? "（但被截断续写的回答跨了版本：前半段由旧权重生成）" : "") + "。";
      } else {
        var k = st.kRoll, kt = 8 - k, dl2 = decodeLat(k);
        var rl = { name: k + " 张推理卡", blocks: [] }, tl = { name: kt + " 张训练卡", blocks: [] }; lanes.push(rl, tl);
        var rEnd = [], tDone = [], rBusy = 0, tBusy = 0, tr = 0, tt = 0;
        for (it = 0; it < ITER; it++) {
          L = lengths(11 + it * 7); maxL = Math.max.apply(null, L); sum = L.reduce(function (a, b) { return a + b; }, 0);
          // rollout 第 it 步需要的权重版本：同步=上一步训练完成；异步=上上步训练完成（允许落后 1 个版本）
          var need = st.mode === "disagg" ? it - 1 : it - 2;
          var start = Math.max(tr, need >= 0 ? tDone[need] + SYNC : 0);
          if (need >= 0) rl.blocks.push({ k: "sync", t0: tDone[need], t1: tDone[need] + SYNC });
          // 异步：回答一结束就补入新 prompt（AReaL 式），推理卡槽位保持满载，耗时 ≈ 平均长度而不是最长长度
          var Ld = L.slice(); if (st.mode === "async") { var mL = sum / N; Ld = L.map(function () { return mL; }); maxL = mL; }
          var R2 = maxL * dl2; rl.blocks.push({ k: "roll", t0: start, t1: start + R2, L: Ld, dl: dl2 }); rBusy += sum * dl2 / N;
          tr = start + R2; rEnd.push(tr);
          var ts = Math.max(tt, tr + REW); tl.blocks.push({ k: "rew", t0: tr, t1: tr + REW });
          var T2 = trainTime(sum, kt); tl.blocks.push({ k: "train", t0: ts, t1: ts + T2 }); tBusy += T2; tt = ts + T2; tDone.push(tt);
        }
        tEnd = Math.max(tt, tr);
        var util = (rBusy * k + tBusy * kt) / (8 * tEnd);
        summary = "推理卡利用率 ≈ <b>" + Math.round(rBusy / tEnd * 100) + "%</b>，训练卡 ≈ <b>" + Math.round(tBusy / tEnd * 100) +
          "%</b>，8 卡加权 ≈ <b>" + Math.round(util * 100) + "%</b>；" + ITER + " 步总耗时 " + tEnd.toFixed(0) + "。" +
          (st.mode === "async" ? "第 k 步的数据由第 k−2 步训练后的权重生成（落后 1 个版本），需要 off-policy 修正。" : "数据全部 on-policy。");
      }
      info.innerHTML = summary + "<br><span style='color:#777'>示意模型：长度服从对数正态（均值 400 token）；decode 受最长回答限制；训练耗时 ∝ token 数 / 卡数；奖励 6、同步 4 个时间单位。数字只用于比较趋势。</span>";
    }
    var COL = { roll: "#64b5f6", rew: "#ffb74d", train: "#81c784", sync: "#ba68c8" };
    var NAME = { roll: "rollout", rew: "奖励", train: "训练", sync: "同步权重" };
    function draw() {
      var W = 680, LH = 70, H = 40 + lanes.length * (LH + 16) + 40, x0 = 110, sc = (W - x0 - 10) / tEnd;
      var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: "100%" });
      lanes.forEach(function (ln, li) {
        var y = 30 + li * (LH + 16);
        var nm = ln.name.split("（"); svg.appendChild(el("text", { x: 4, y: y + LH / 2 + (nm.length > 1 ? -4 : 4), "font-size": 12 }, nm[0]));
        if (nm.length > 1) svg.appendChild(el("text", { x: 4, y: y + LH / 2 + 12, "font-size": 11, fill: "#555" }, "（" + nm[1]));
        svg.appendChild(el("rect", { x: x0, y: y, width: W - x0 - 10, height: LH, fill: "#f5f5f5" }));
        ln.blocks.forEach(function (b) {
          if (b.t0 > st.t) return;
          var t1 = Math.min(b.t1, st.t), bx = x0 + b.t0 * sc, bw = Math.max(0.5, (t1 - b.t0) * sc);
          if (b.k === "roll") {
            // 利用率曲线：t 时刻仍在生成的回答比例
            svg.appendChild(el("rect", { x: bx, y: y, width: bw, height: LH, fill: COL.roll, "fill-opacity": 0.18 }));
            var pts = [bx + "," + (y + LH)], n = 40;
            for (var j = 0; j <= n; j++) {
              var tt = b.t0 + (b.t1 - b.t0) * j / n; if (tt > t1) break;
              var tok = (tt - b.t0) / b.dl, act = b.L.filter(function (x) { return x > tok; }).length / b.L.length;
              pts.push((x0 + tt * sc) + "," + (y + LH - act * LH));
            }
            pts.push((x0 + t1 * sc) + "," + (y + LH));
            svg.appendChild(el("polygon", { points: pts.join(" "), fill: COL.roll }));
          } else {
            var full = b.k === "train";
            svg.appendChild(el("rect", { x: bx, y: full ? y : y + LH - 6, width: bw, height: full ? LH : 6, fill: COL[b.k] }));
          }
        });
      });
      var cx = x0 + st.t * sc; svg.appendChild(el("line", { x1: cx, y1: 24, x2: cx, y2: H - 38, stroke: "#333", "stroke-dasharray": "3,3" }));
      var lx = x0; ["roll", "rew", "train", "sync"].forEach(function (k) { svg.appendChild(el("rect", { x: lx, y: H - 30, width: 12, height: 10, fill: COL[k] })); svg.appendChild(el("text", { x: lx + 16, y: H - 21, "font-size": 11 }, NAME[k])); lx += 90; });
      svg.appendChild(el("text", { x: x0, y: H - 5, "font-size": 11, fill: "#555" }, "块高度 = GPU 利用率；细条 = GPU 空闲"));
      svg.appendChild(el("text", { x: x0, y: 16, "font-size": 11, fill: "#555" }, "时间 →  t = " + st.t.toFixed(0) + " / " + tEnd.toFixed(0)));
      holder.innerHTML = ""; holder.appendChild(svg);
    }
    build();
    function loop() { if (st.playing) { st.t += tEnd / 300; if (st.t > tEnd * 1.08) st.t = 0; } draw(); requestAnimationFrame(loop); }
    loop();
  })();

  // ======================= (2) GRPO 优势计算器 =======================
  (function () {
    var root = document.getElementById("viz-15-adv");
    if (!root) return;
    var G = 8;
    var rew = [1, 0, 0, 1, 0, 0, 0, 1], len = [120, 300, 80, 900, 200, 150, 2000, 400];
    var ctl = h("div", undefined, "font-size:14px;line-height:2"); var holder = h("div"); var info = h("div", undefined, "font-size:14px");
    root.appendChild(ctl); root.appendChild(holder); root.appendChild(info);
    ctl.appendChild(h("span", "点击柱子在 0/1 间切换奖励；下方输入框改回答长度（token）。 "));
    var preset = h("select"); [["mix", "3 对 5 错"], ["all1", "全对"], ["one", "1 对 7 错"], ["seven", "7 对 1 错"]].forEach(function (p) { var o = h("option", p[1]); o.value = p[0]; preset.appendChild(o); });
    preset.onchange = function () { var v = preset.value; rew = v === "all1" ? [1,1,1,1,1,1,1,1] : v === "one" ? [1,0,0,0,0,0,0,0] : v === "seven" ? [1,1,1,1,1,1,1,0] : [1,0,0,1,0,0,0,1]; draw(); };
    ctl.appendChild(preset);
    var lenRow = h("div", undefined, "display:flex;gap:4px;flex-wrap:wrap");
    var inputs = [];
    for (var i = 0; i < G; i++) { (function (i) { var inp = h("input", undefined, "width:60px"); inp.type = "number"; inp.value = len[i]; inp.oninput = function () { len[i] = Math.max(1, +inp.value || 1); draw(); }; inputs.push(inp); lenRow.appendChild(inp); })(i); }
    ctl.appendChild(lenRow);
    function draw() {
      var m = rew.reduce(function (a, b) { return a + b; }, 0) / G;
      var sd = Math.sqrt(rew.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / (G - 1));  // 与 torch.std 一致：无偏
      var A = rew.map(function (r) { return (r - m) / (sd + 1e-6); });
      var totTok = len.reduce(function (a, b) { return a + b; }, 0);
      var wG = A.map(function (a, i) { return a / G / len[i]; });          // GRPO：回答内平均，再回答间平均
      var wD = A.map(function (a) { return a / totTok; });                   // DAPO：全组 token 一起平均
      var W = 680, H = 250, bw = (W - 60) / G, svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: "100%" });
      var mid = 120, sc = 45;
      svg.appendChild(el("line", { x1: 40, y1: mid, x2: W - 10, y2: mid, stroke: "#999" }));
      svg.appendChild(el("text", { x: 2, y: mid + 4, "font-size": 11 }, "A=0"));
      var maxW = Math.max.apply(null, wG.concat(wD).map(Math.abs)) || 1;
      for (var i = 0; i < G; i++) {
        (function (i) {
          var x = 50 + i * bw, a = A[i], y = a >= 0 ? mid - a * sc : mid;
          var r = el("rect", { x: x, y: y, width: bw * 0.5, height: Math.abs(a) * sc + 0.5, fill: a >= 0 ? "#43a047" : "#e53935", cursor: "pointer" });
          r.onclick = function () { rew[i] = 1 - rew[i]; draw(); }; svg.appendChild(r);
          var hit = el("rect", { x: x, y: 20, width: bw * 0.5, height: 200, fill: "transparent", cursor: "pointer" }); hit.onclick = r.onclick; svg.appendChild(hit);
          svg.appendChild(el("text", { x: x, y: 14, "font-size": 11 }, "o" + (i + 1) + " r=" + rew[i]));
          svg.appendChild(el("text", { x: x, y: a >= 0 ? y - 3 : y + Math.abs(a) * sc + 12, "font-size": 11 }, a.toFixed(2)));
          // 每 token 权重小条：蓝=GRPO，紫=DAPO
          var by = 200;
          svg.appendChild(el("rect", { x: x + bw * 0.55, y: by - Math.max(0, wG[i]) / maxW * 30, width: bw * 0.15, height: Math.abs(wG[i]) / maxW * 30 + 0.5, fill: "#1e88e5" }));
          svg.appendChild(el("rect", { x: x + bw * 0.72, y: by - Math.max(0, wD[i]) / maxW * 30, width: bw * 0.15, height: Math.abs(wD[i]) / maxW * 30 + 0.5, fill: "#8e24aa" }));
          svg.appendChild(el("text", { x: x, y: 245, "font-size": 10 }, "|o|=" + len[i]));
        })(i);
      }
      svg.appendChild(el("line", { x1: 40, y1: 200, x2: W - 10, y2: 200, stroke: "#ccc" }));
      svg.appendChild(el("text", { x: 2, y: 196, "font-size": 10 }, "每token"));
      svg.appendChild(el("text", { x: 2, y: 208, "font-size": 10 }, "权重"));
      holder.innerHTML = ""; holder.appendChild(svg);
      var msg = "组均值 mean = " + m.toFixed(3) + "，标准差 std = " + sd.toFixed(3) + "。";
      if (sd === 0) msg += " <b>全组奖励相同：所有优势为 0，这组 " + totTok + " 个 token 对梯度没有贡献</b>（DAPO 的 dynamic sampling 会过滤这种组）。";
      msg += "<br>小条（同一比例尺）：<span style='color:#1e88e5'>蓝 = 原版 GRPO 每个 token 的权重 A_i/(G·|o_i|)</span>，<span style='color:#8e24aa'>紫 = DAPO token 级 A_i/Σ|o_j|</span>。长回答在 GRPO 下每个 token 分到的权重更小。";
      info.innerHTML = msg;
    }
    draw();
  })();
})();
