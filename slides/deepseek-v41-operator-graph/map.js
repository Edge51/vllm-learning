/* DeepSeek-V4.1-Flash 算子调用总图 v4 · 单张连通图
 *  - 全部节点来自 ops-data（真实逐算子调用），合并成一张图（不再分 5 节）
 *  - 纵向按最长路径分层（row），横向按泳道（col）；主干 lane 0
 *  - 缩放：滚轮 / 按钮 / 点击方框局部放大 / 双击放大；缩小时只显示主干，放大显示分支/细节
 *  - GEMM：实线箭头 = 激活值来源；虚线 W 芯片 = 权重矩阵
 *  - 门控激活 act = 尖朝下的三角形
 */
(function () {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";
  const MONO = "'SF Mono','JetBrains Mono',Consolas,'Liberation Mono',monospace";
  const SANS = "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif";

  const SHAPES = {
    gemm:    { stroke: "#4338ca", fill: "#eef2ff" },
    attn:    { stroke: "#0369a1", fill: "#f0f9ff" },
    norm:    { stroke: "#047857", fill: "#ecfdf5" },
    rope:    { stroke: "#6d28d9", fill: "#f5f3ff" },
    quant:   { stroke: "#a16207", fill: "#fefce8" },
    softmax: { stroke: "#9d174d", fill: "#fdf2f8" },
    topk:    { stroke: "#be123c", fill: "#fff1f2" },
    add:     { stroke: "#15803d", fill: "#f0fdf4" },
    cache:   { stroke: "#7c3aed", fill: "#faf5ff" },
    comm:    { stroke: "#c2410c", fill: "#fff7ed" },
    act:     { stroke: "#0f766e", fill: "#f0fdfa" },
    io:      { stroke: "#475569", fill: "#f1f5f9" },
    ops:     { stroke: "#64748b", fill: "#f8fafc" },
  };
  const EDGE = {
    default: "#94a3b8", kv: "#8b5cf6", expert: "#10b981",
    shared: "#f59e0b", special: "#f59e0b", weight: "#4338ca",
  };

  const NODE_W = 200, NODE_H = 44, RH = 66, COLGAP = 330;
  const CHIP_W = 100, CHIP_H = 26;
  const X0 = 40, Y0 = 40;
  const LOD_BR = 0.20, LOD_SUB = 0.28, LOD_CHIP = 0.42;

  let vp = null, world = null, tipEl = null;
  const state = { fw: "vllm", k: 1, tx: 0, ty: 0, W: 1000, H: 1000 };

  function el(tag, attrs) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function rounded(x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    return `M ${x + r} ${y} L ${x + w - r} ${y} Q ${x + w} ${y} ${x + w} ${y + r} ` +
           `L ${x + w} ${y + h - r} Q ${x + w} ${y + h} ${x + w - r} ${y + h} ` +
           `L ${x + r} ${y + h} Q ${x} ${y + h} ${x} ${y + h - r} ` +
           `L ${x} ${y + r} Q ${x} ${y} ${x + r} ${y} Z`;
  }
  function shapePath(shape, x, y, w, h) {
    const cx = x + w / 2, cy = y + h / 2;
    switch (shape) {
      case "gemm": {
        const inset = Math.min(24, w * 0.15), gw = Math.min(20, w * 0.12), gh = Math.min(10, h * 0.25);
        return `M ${x} ${y} L ${cx - gw} ${y} L ${cx} ${y + gh} L ${cx + gw} ${y} ` +
               `L ${x + w} ${y} L ${x + w - inset} ${y + h} L ${x + inset} ${y + h} Z`;
      }
      case "rope": {
        const n = Math.min(20, w * 0.1);
        return `M ${x + n} ${y} L ${x + w - n} ${y} L ${x + w} ${cy} ` +
               `L ${x + w - n} ${y + h} L ${x + n} ${y + h} L ${x} ${cy} Z`;
      }
      case "quant": {
        const s = Math.min(14, w * 0.09);
        return `M ${x + s} ${y} L ${x + w} ${y} L ${x + w - s} ${y + h} L ${x} ${y + h} Z`;
      }
      case "topk": {
        // 宽菱形（平顶六边形）：给文字留出宽度
        const n = Math.min(44, w * 0.22);
        return `M ${x + n} ${y} L ${x + w - n} ${y} L ${x + w} ${cy} ` +
               `L ${x + w - n} ${y + h} L ${x + n} ${y + h} L ${x} ${cy} Z`;
      }
      case "cache": {
        const ry = 8;
        return `M ${x} ${y + ry} A ${w / 2} ${ry} 0 0 1 ${x + w} ${y + ry} ` +
               `L ${x + w} ${y + h - ry} A ${w / 2} ${ry} 0 0 1 ${x} ${y + h - ry} Z`;
      }
      case "comm":
        return rounded(x, y, w, h, 12);
      case "act": {
        // 门控：上宽下窄的倒三角（底部截平，给第二行文字留空间）
        const bw = w * 0.42;
        return `M ${x} ${y} L ${x + w} ${y} L ${cx + bw / 2} ${y + h} L ${cx - bw / 2} ${y + h} Z`;
      }
      case "softmax":
      case "add":
        return rounded(x, y, w, h, h / 2);
      default:
        return rounded(x, y, w, h, 10);
    }
  }
  function textWidth(s, size) {
    let w = 0;
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (c > 0x2e80) w += size;
      else if (c > 0x2000) w += size * 0.7;
      else w += size * 0.56;
    }
    return w;
  }
  function fitFont(s, base, maxW, min) {
    let fs = base;
    while (fs > min && textWidth(s, fs) > maxW) fs -= 0.5;
    return fs;
  }
  // 按形状可用宽度收缩 + 超长截断
  function fitText(s, base, maxW, min) {
    let fs = fitFont(s, base, maxW, min);
    let out = s;
    if (textWidth(out, fs) > maxW) {
      while (out.length > 2 && textWidth(out + "…", fs) > maxW) out = out.slice(0, -1);
      out = out + "…";
    }
    return { fs, text: out };
  }
  function shapeMaxW(kind) {
    switch (kind) {
      case "gemm": return { l: 0.78, s: 0.62 };
      case "rope": return { l: 0.84, s: 0.70 };
      case "quant": return { l: 0.84, s: 0.70 };
      case "topk": return { l: 0.68, s: 0.66 };
      case "act": return { l: 0.66, s: 0.42 };
      case "softmax": case "add": return { l: 0.84, s: 0.74 };
      case "cache": return { l: 0.86, s: 0.76 };
      case "comm": return { l: 0.84, s: 0.74 };
      default: return { l: 0.88, s: 0.78 };
    }
  }

  function showTip(ev, n) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.style.cssText = "position:fixed;z-index:999;display:none;max-width:440px;padding:10px 12px;" +
        "border-radius:10px;background:#fff;border:1px solid #cbd5e1;box-shadow:0 12px 32px rgba(15,23,42,.18);" +
        "font-size:12px;color:#1f2328;line-height:1.55;pointer-events:none;";
      document.body.appendChild(tipEl);
    }
    tipEl.innerHTML = "";
    const add = (txt, css) => {
      const d = document.createElement("div");
      d.style.cssText = css;
      d.textContent = txt;
      tipEl.appendChild(d);
    };
    add(n.label, "font-weight:700;font-size:13px;");
    if (n.sub) add(n.sub, "color:#6b7280;font-family:" + MONO + ";font-size:11px;margin-top:3px;");
    if (n.wt) add("W  " + n.wt, "color:#4338ca;font-family:" + MONO + ";font-size:11px;margin-top:3px;");
    if (n.tag) add("标签：" + n.tag, "color:#b45309;font-size:11px;margin-top:3px;");
    if (n.ev) add("源码：" + n.ev, "color:#6d28d9;font-family:" + MONO + ";font-size:10.5px;margin-top:3px;word-break:break-all;");
    tipEl.style.display = "block";
    const r = tipEl.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 12;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 12;
    tipEl.style.left = x + "px";
    tipEl.style.top = y + "px";
  }
  function hideTip() { if (tipEl) tipEl.style.display = "none"; }

  // ---------------- 绘制 ----------------
  function drawNode(parent, n, x, y, isSpine) {
    const cls = isSpine ? "sp" : "br";
    const g = el("g", { class: "gnode " + cls });
    const col = SHAPES[n.kind] || SHAPES.ops;
    g.appendChild(el("path", {
      d: shapePath(n.kind, x, y, NODE_W, NODE_H),
      fill: col.fill, stroke: col.stroke, "stroke-width": n.kind === "attn" ? 1.8 : 1.5,
    }));
    if (n.kind === "comm") {
      g.appendChild(el("rect", {
        x: x + 5, y: y + 5, width: NODE_W - 10, height: NODE_H - 10, rx: 8,
        fill: "none", stroke: col.stroke, "stroke-width": 1, "stroke-opacity": 0.55,
      }));
    }
    const cx = x + NODE_W / 2, cy = y + NODE_H / 2;
    const mw = shapeMaxW(n.kind);
    const ft1 = fitText(n.label, 13, NODE_W * mw.l, 7.5);
    const t1 = el("text", {
      x: cx, y: n.sub ? cy - 5 : cy + 4, "text-anchor": "middle",
      "font-size": ft1.fs, "font-weight": "600", fill: "#111827", "font-family": SANS,
    });
    t1.textContent = ft1.text;
    g.appendChild(t1);
    if (n.sub) {
      const ft2 = fitText(n.sub, 9.5, NODE_W * mw.s, 6.5);
      const t2 = el("text", {
        x: cx, y: cy + 11, "text-anchor": "middle", "font-size": ft2.fs,
        fill: "#6b7280", "font-family": MONO, class: "sub",
      });
      t2.textContent = ft2.text;
      g.appendChild(t2);
    }
    // 标签（变体/投机）画在节点上方右侧，避免压住节点内文字
    let tagTxt = n.tag || "";
    if (n.spec) tagTxt = tagTxt ? tagTxt + " · 投机" : "投机";
    if (tagTxt) {
      const ft3 = fitText(tagTxt, 8.5, NODE_W, 6);
      const t3 = el("text", {
        x: x + NODE_W, y: y - 6, "text-anchor": "end",
        "font-size": ft3.fs, fill: "#b45309", "font-weight": "600", class: "sub",
      });
      t3.textContent = ft3.text;
      g.appendChild(t3);
    }
    // 输出节点：加外框 + 「输出」标记
    if (n.out) {
      g.appendChild(el("rect", {
        x: x - 7, y: y - 7, width: NODE_W + 14, height: NODE_H + 14, rx: 14,
        fill: "none", stroke: "#111827", "stroke-width": 2,
      }));
      const to = el("text", {
        x: x - 4, y: y - 6, "text-anchor": "start", "font-size": "12",
        "font-weight": "700", fill: "#111827", "font-family": SANS, class: "sp",
      });
      to.textContent = "输出";
      g.appendChild(to);
    }
    g.setAttribute("data-bbox", `${x},${y},${NODE_W},${NODE_H}`);
    g.style.cursor = "zoom-in";
    g.addEventListener("mousemove", ev => showTip(ev, n));
    g.addEventListener("mouseleave", hideTip);
    parent.appendChild(g);

    if (n.wt) {
      const chipX = x + NODE_W + 14, chipY = y + (NODE_H - CHIP_H) / 2;
      const cg = el("g", { class: "chip" });
      cg.appendChild(el("rect", {
        x: chipX, y: chipY, width: CHIP_W, height: CHIP_H, rx: 7,
        fill: "#fbfbff", stroke: "#a5b4fc", "stroke-width": 1.1, "stroke-dasharray": "4 3",
      }));
      const nm = "W " + n.wt;
      const fs = fitFont(nm, 10, CHIP_W - 12, 6);
      const tt = el("text", {
        x: chipX + 6, y: chipY + CHIP_H / 2 + 3.5, "font-size": fs,
        fill: "#4338ca", "font-weight": "600", "font-family": MONO,
      });
      tt.textContent = nm;
      cg.appendChild(tt);
      parent.appendChild(cg);
      const ag = el("g", { class: "chip" });
      ag.appendChild(el("path", {
        d: `M ${chipX} ${chipY + CHIP_H / 2} L ${x + NODE_W} ${y + NODE_H / 2}`,
        fill: "none", stroke: EDGE.weight, "stroke-width": 1.2, "marker-end": "url(#arr-weight)",
      }));
      parent.appendChild(ag);
    }
  }

  function drawEdge(parent, a, b, tone, isSpineEdge, label) {
    const acx = a.x + a.w / 2, acy = a.y + a.h / 2;
    const bcx = b.x + b.w / 2, bcy = b.y + b.h / 2;
    let d, lx, ly;
    if (a.col === b.col) {
      const ay = a.y + a.h, by = b.y;
      const my = (ay + by) / 2;
      d = `M ${acx} ${ay} C ${acx} ${my} ${bcx} ${my} ${bcx} ${by}`;
      lx = acx; ly = my;
    } else if (b.col > a.col) {
      const sx = a.x + a.w, ex = b.x;
      const mx = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
      lx = mx; ly = (acy + bcy) / 2;
    } else {
      const sx = a.x, ex = b.x + b.w;
      const mx = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
      lx = mx; ly = (acy + bcy) / 2;
    }
    const g = el("g", { class: isSpineEdge ? "sp" : "br" });
    g.appendChild(el("path", {
      d, fill: "none", stroke: EDGE[tone] || EDGE.default,
      "stroke-width": 1.5, "stroke-opacity": 0.78,
      "marker-end": `url(#arr-${tone || "default"})`,
    }));
    if (label) {
      const fs = 10;
      const tw = textWidth(label, fs);
      g.appendChild(el("rect", {
        x: lx - tw / 2 - 5, y: ly - 9, width: tw + 10, height: 18, rx: 9,
        fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1,
      }));
      const tt = el("text", {
        x: lx, y: ly + 3.6, "text-anchor": "middle", "font-size": fs,
        fill: "#475569", "font-weight": "600", "font-family": MONO,
      });
      tt.textContent = label;
      g.appendChild(tt);
    }
    parent.appendChild(g);
  }

  // ---------------- 构建 ----------------
  function build(fw) {
    const d = MAP_DATA[fw];
    vp.innerHTML = "";
    world = el("g", { class: "world" });
    vp.appendChild(world);

    const W = X0 * 2 + (d.lanes - 1) * COLGAP + NODE_W + 14 + CHIP_W;
    const H = Y0 * 2 + d.rows * RH;
    state.W = W;
    state.H = H;

    const defs = el("defs", {});
    Object.keys(EDGE).forEach(tone => {
      const m = el("marker", {
        id: "arr-" + tone, viewBox: "0 0 10 10", refX: "9", refY: "5",
        markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse",
      });
      m.appendChild(el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: EDGE[tone] }));
      defs.appendChild(m);
    });
    world.appendChild(defs);

    const pos = {};
    d.nodes.forEach(n => {
      n.x = X0 + n.col * COLGAP;
      n.y = Y0 + n.row * RH;
      n.w = NODE_W;
      n.h = NODE_H;
      pos[n.id] = n;
    });

    // 边
    (d.edges || []).forEach(e => {
      const a = pos[e.from], b = pos[e.to];
      if (!a || !b) return;
      const isSpineEdge = !!a.sp && !!b.sp;
      drawEdge(world, a, b, e.tone, isSpineEdge, e.label);
    });
    (d.back || []).forEach(e => {
      const a = pos[e.from], b = pos[e.to];
      if (!a || !b) return;
      const g = el("g", { class: "br" });
      const sx = a.x + a.w, sy = a.y + a.h / 2;
      const ex = b.x + b.w, ey = b.y + b.h / 2;
      g.appendChild(el("path", {
        d: `M ${sx} ${sy} C ${sx + 50} ${sy} ${ex + 50} ${ey} ${ex} ${ey}`,
        fill: "none", stroke: EDGE.default, "stroke-width": 1.3, "stroke-dasharray": "5 4",
        "stroke-opacity": 0.7, "marker-end": "url(#arr-default)",
      }));
      world.appendChild(g);
    });

    // ×40 循环边（左侧外绕）
    if (d.loop && pos[d.loop.from] && pos[d.loop.to]) {
      const a = pos[d.loop.from], b = pos[d.loop.to];
      const g = el("g", { class: "sp" });
      const xl = 14;
      const sy = a.y + a.h / 2, ty = b.y + b.h / 2;
      g.appendChild(el("path", {
        d: `M ${a.x} ${sy} L ${xl} ${sy} L ${xl} ${ty} L ${b.x} ${ty}`,
        fill: "none", stroke: "#475569", "stroke-width": 1.8, "stroke-dasharray": "7 5",
        "stroke-opacity": 0.75, "marker-end": "url(#arr-default)",
      }));
      const ly = (sy + ty) / 2;
      g.appendChild(el("rect", { x: 2, y: ly - 10, width: 26, height: 20, rx: 6, fill: "#ffffff", stroke: "#e5e7eb" }));
      const t = el("text", { x: 15, y: ly + 4, "text-anchor": "middle", "font-size": "11", fill: "#475569", "font-weight": "600", "font-family": SANS });
      t.textContent = d.loop.label || "×40";
      g.appendChild(t);
      world.appendChild(g);
    }

    // 节点
    d.nodes.forEach(n => drawNode(world, n, n.x, n.y, !!n.sp));

    apply();
    fitWidth();
    drawMinimap();
  }

  // ---------------- 视图 ----------------
  function apply() {
    if (!world) return;
    world.setAttribute("transform", `translate(${state.tx},${state.ty}) scale(${state.k})`);
    const k = state.k;
    const showBr = k >= LOD_BR, showSub = k >= LOD_SUB, showChip = k >= LOD_CHIP;
    world.querySelectorAll(".br").forEach(e => { e.style.display = showBr ? "" : "none"; });
    world.querySelectorAll(".sub").forEach(e => { e.style.display = showSub ? "" : "none"; });
    world.querySelectorAll(".chip").forEach(e => { e.style.display = showChip ? "" : "none"; });
    const zl = document.getElementById("zoomLabel");
    if (zl) zl.textContent = Math.round(k * 100) + "%";
    updateMinimap();
  }
  function fit() {
    const vw = vp.clientWidth, vh = vp.clientHeight;
    const k = Math.min(vw / state.W, vh / state.H) * 0.98;
    state.k = k;
    state.tx = (vw - state.W * k) / 2;
    state.ty = (vh - state.H * k) / 2;
    apply();
  }
  function fitWidth() {
    const vw = vp.clientWidth;
    const k = Math.min(vw / state.W, 0.9);
    state.k = k;
    state.tx = (vw - state.W * k) / 2;
    state.ty = 8;
    apply();
  }
  function zoomAt(factor, cx, cy) {
    const k2 = Math.max(0.1, Math.min(4, state.k * factor));
    const f = k2 / state.k;
    state.tx = cx - (cx - state.tx) * f;
    state.ty = cy - (cy - state.ty) * f;
    state.k = k2;
    apply();
  }
  function zoomTo(bbox, pad) {
    pad = pad == null ? 30 : pad;
    const [bx, by, bw, bh] = bbox;
    const vw = vp.clientWidth, vh = vp.clientHeight;
    const k = Math.max(0.1, Math.min(3, Math.min(vw / (bw + pad * 2), vh / (bh + pad * 2))));
    const tx = (vw - bw * k) / 2 - bx * k;
    const ty = (vh - bh * k) / 2 - by * k;
    animateTo(k, tx, ty);
  }
  let anim = null;
  function animateTo(k, tx, ty) {
    if (anim) cancelAnimationFrame(anim);
    const k0 = state.k, tx0 = state.tx, ty0 = state.ty;
    const t0 = performance.now(), dur = 280;
    function step(t) {
      const p = Math.min(1, (t - t0) / dur);
      const e = 1 - Math.pow(1 - p, 3);
      state.k = k0 + (k - k0) * e;
      state.tx = tx0 + (tx - tx0) * e;
      state.ty = ty0 + (ty - ty0) * e;
      apply();
      if (p < 1) anim = requestAnimationFrame(step);
    }
    anim = requestAnimationFrame(step);
  }

  // ---------------- 交互 ----------------
  // ---------------- 缩略导航图 ----------------
  function drawMinimap() {
    const mm = document.getElementById("mm");
    if (!mm) return;
    mm.innerHTML = "";
    const d = MAP_DATA[state.fw];
    const box = document.getElementById("minimap");
    const MW = box.clientWidth - 12, MH = box.clientHeight - 12;
    const s = Math.min(MW / state.W, MH / state.H);
    mm.setAttribute("width", Math.round(state.W * s));
    mm.setAttribute("height", Math.round(state.H * s));
    mm.setAttribute("viewBox", `0 0 ${state.W} ${state.H}`);
    const ns = "http://www.w3.org/2000/svg";
    d.nodes.forEach(n => {
      const r = document.createElementNS(ns, "rect");
      r.setAttribute("x", n.col * COLGAP + X0 - 6);
      r.setAttribute("y", n.row * RH + Y0 - 8);
      r.setAttribute("width", 64);
      r.setAttribute("height", 24);
      r.setAttribute("fill", n.sp ? "#1d4ed8" : "#cbd5e1");
      r.setAttribute("opacity", n.sp ? "0.9" : "0.55");
      mm.appendChild(r);
    });
    const vr = document.createElementNS(ns, "rect");
    vr.id = "mmvp";
    vr.setAttribute("fill", "rgba(37,99,235,.12)");
    vr.setAttribute("stroke", "#2563eb");
    mm.appendChild(vr);
    mm.onclick = ev => {
      const r = mm.getBoundingClientRect();
      const wx = (ev.clientX - r.left) / r.width * state.W;
      const wy = (ev.clientY - r.top) / r.height * state.H;
      state.tx = vp.clientWidth / 2 - wx * state.k;
      state.ty = vp.clientHeight / 2 - wy * state.k;
      apply();
    };
  }
  function updateMinimap() {
    const vr = document.getElementById("mmvp");
    if (!vr) return;
    vr.setAttribute("x", -state.tx / state.k);
    vr.setAttribute("y", -state.ty / state.k);
    vr.setAttribute("width", vp.clientWidth / state.k);
    vr.setAttribute("height", vp.clientHeight / state.k);
    vr.setAttribute("stroke-width", 18 / state.k);
  }

  function init() {
    vp = document.getElementById("vp");
    if (!vp || !window.MAP_DATA) return;
    const params = new URLSearchParams(location.search);
    const initFw = params.get("fw") || "vllm";
    state.fw = MAP_DATA[initFw] ? initFw : "vllm";

    document.querySelectorAll(".tab").forEach(btn => {
      btn.addEventListener("click", () => {
        const fw = btn.getAttribute("data-fw");
        if (!MAP_DATA[fw]) return;
        state.fw = fw;
        document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
        build(fw);
      });
      btn.classList.toggle("active", btn.getAttribute("data-fw") === state.fw);
    });

    build(state.fw);

    if (params.get("zoom")) {
      const z = parseFloat(params.get("zoom"));
      if (isFinite(z) && z > 0) {
        state.k = z;
        state.tx = (vp.clientWidth - state.W * z) / 2;
        state.ty = (vp.clientHeight - state.H * z) / 2;
        apply();
      }
    }

    const zin = document.getElementById("zin");
    const zout = document.getElementById("zout");
    const zfit = document.getElementById("zfit");
    const z100 = document.getElementById("z100");
    if (zin) zin.addEventListener("click", () => zoomAt(1.25, vp.clientWidth / 2, vp.clientHeight / 2));
    if (zout) zout.addEventListener("click", () => zoomAt(1 / 1.25, vp.clientWidth / 2, vp.clientHeight / 2));
    if (zfit) zfit.addEventListener("click", fit);
    const zoutNode = document.getElementById("zoutNode");
    if (zoutNode) zoutNode.addEventListener("click", () => {
      const d = MAP_DATA[state.fw];
      const n = d.nodes.find(x => x.out);
      if (n) zoomTo([n.col * COLGAP + X0 - 40, n.row * RH + Y0 - 40, NODE_W + 80, NODE_H + 80]);
    });
    if (z100) z100.addEventListener("click", () => {
      state.k = 1;
      state.tx = (vp.clientWidth - state.W) / 2;
      state.ty = (vp.clientHeight - state.H) / 2;
      apply();
    });

    vp.addEventListener("wheel", ev => {
      ev.preventDefault();
      const r = vp.getBoundingClientRect();
      zoomAt(ev.deltaY < 0 ? 1.12 : 1 / 1.12, ev.clientX - r.left, ev.clientY - r.top);
    }, { passive: false });

    let drag = null;
    vp.addEventListener("pointerdown", ev => {
      drag = { x: ev.clientX, y: ev.clientY, tx: state.tx, ty: state.ty, moved: 0, target: ev.target };
      try { vp.setPointerCapture(ev.pointerId); } catch (e) {}
      vp.style.cursor = "grabbing";
    });
    vp.addEventListener("pointermove", ev => {
      if (!drag) return;
      const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
      drag.moved = Math.max(drag.moved, Math.abs(dx) + Math.abs(dy));
      state.tx = drag.tx + dx;
      state.ty = drag.ty + dy;
      apply();
    });
    vp.addEventListener("pointerup", ev => {
      if (!drag) return;
      const moved = drag.moved;
      const drag_target = drag.target;
      drag = null;
      vp.style.cursor = "grab";
      if (moved > 6) return;
      const t = drag_target && drag_target.closest && drag_target.closest("[data-bbox]");
      if (t) {
        const bb = t.getAttribute("data-bbox").split(",").map(Number);
        zoomTo(bb);
      }
    });
    vp.addEventListener("dblclick", ev => {
      const r = vp.getBoundingClientRect();
      zoomAt(1.6, ev.clientX - r.left, ev.clientY - r.top);
    });

    window.addEventListener("keydown", ev => {
      if (ev.key === "+" || ev.key === "=") zoomAt(1.2, vp.clientWidth / 2, vp.clientHeight / 2);
      else if (ev.key === "-") zoomAt(1 / 1.2, vp.clientWidth / 2, vp.clientHeight / 2);
      else if (ev.key === "0") fit();
    });

    window.addEventListener("resize", () => { if (state.k <= LOD_BR) fit(); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
