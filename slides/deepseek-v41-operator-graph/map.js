/* DeepSeek-V4.1-Flash 算子调用总图 v3 · 可缩放渲染器
 *  - 细粒度 = 真实逐算子调用（来自 ops-data）
 *  - 滚轮缩放 / 拖拽平移 / 点击方框局部放大 / 双击放大
 *  - 语义缩放（LOD）：缩小时只显示大结构；放大显示分节；再放大显示真实算子
 *  - GEMM 标注：实线箭头 = 激活值（上一步结果）来源；虚线 W 芯片 = 权重矩阵
 *  - 门控激活（act）= 尖朝下的三角形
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
    default: "#94a3b8",
    kv:      "#8b5cf6",
    expert:  "#10b981",
    shared:  "#f59e0b",
    special: "#f59e0b",
    weight:  "#4338ca",
  };

  const NODE_W = 200, NODE_H = 46, RH = 72, COLGAP = 330;
  const CHIP_W = 110, CHIP_H = 28;
  const BAND_HEADER = 84;
  const LOD1 = 0.14, LOD2 = 0.5, SUMK = 0.35;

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
        const inset = Math.min(24, w * 0.15);
        const gw = Math.min(20, w * 0.12);
        const gh = Math.min(11, h * 0.26);
        return `M ${x} ${y} L ${cx - gw} ${y} L ${cx} ${y + gh} L ${cx + gw} ${y} ` +
               `L ${x + w} ${y} L ${x + w - inset} ${y + h} L ${x + inset} ${y + h} Z`;
      }
      case "rope": {
        const n = Math.min(14, w * 0.09);
        return `M ${x + n} ${y} L ${x + w - n} ${y} L ${x + w} ${cy} ` +
               `L ${x + w - n} ${y + h} L ${x + n} ${y + h} L ${x} ${cy} Z`;
      }
      case "quant": {
        const s = Math.min(14, w * 0.09);
        return `M ${x + s} ${y} L ${x + w} ${y} L ${x + w - s} ${y + h} L ${x} ${y + h} Z`;
      }
      case "topk":
        return `M ${cx} ${y} L ${x + w} ${cy} L ${cx} ${y + h} L ${x} ${cy} Z`;
      case "cache": {
        const ry = 8;
        return `M ${x} ${y + ry} A ${w / 2} ${ry} 0 0 1 ${x + w} ${y + ry} ` +
               `L ${x + w} ${y + h - ry} A ${w / 2} ${ry} 0 0 1 ${x} ${y + h - ry} Z`;
      }
      case "comm":
        return rounded(x, y, w, h, 12);
      case "act":
        // 门控激活：尖朝下的三角形（门控过滤）
        return `M ${x} ${y} L ${x + w} ${y} L ${cx} ${y + h} Z`;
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

  // ---------------- tooltip ----------------
  function showTip(ev, n) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.style.cssText = "position:fixed;z-index:999;display:none;max-width:420px;padding:10px 12px;" +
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

  // ---------------- 节点绘制 ----------------
  function drawOp(parent, n, x, y, lv, opts) {
    opts = opts || {};
    const g = el("g", { class: "gnode " + lv });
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
    const maxW = NODE_W - 24;
    const big = !!opts.big;
    const fs1 = fitFont(n.label, big ? 26 : 13, maxW, big ? 12 : 8);
    const t1 = el("text", {
      x: cx, y: n.sub ? cy - 5 : cy + 4, "text-anchor": "middle",
      "font-size": fs1, "font-weight": "600", fill: "#111827", "font-family": SANS,
    });
    t1.textContent = n.label;
    g.appendChild(t1);
    if (n.sub) {
      const fs2 = fitFont(n.sub, big ? 12 : 10, maxW, big ? 7 : 7);
      const t2 = el("text", {
        x: cx, y: cy + 11, "text-anchor": "middle", "font-size": fs2,
        fill: "#6b7280", "font-family": MONO,
      });
      t2.textContent = n.sub;
      g.appendChild(t2);
    }
    if (n.tag) {
      const t3 = el("text", {
        x: x + NODE_W - 7, y: y + 12, "text-anchor": "end",
        "font-size": "9", fill: "#b45309", "font-weight": "600",
      });
      t3.textContent = n.tag;
      g.appendChild(t3);
    }
    g.setAttribute("data-bbox", `${x},${y},${NODE_W},${NODE_H}`);
    g.style.cursor = "zoom-in";
    g.addEventListener("mousemove", ev => showTip(ev, n));
    g.addEventListener("mouseleave", hideTip);
    parent.appendChild(g);

    // 权重芯片
    if (n.wt) {
      const chipX = x + NODE_W + 14, chipY = y + (NODE_H - CHIP_H) / 2;
      const cg = el("g", { class: lv });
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
      const ag = el("g", { class: lv });
      ag.appendChild(el("path", {
        d: `M ${chipX} ${chipY + CHIP_H / 2} L ${x + NODE_W} ${y + NODE_H / 2}`,
        fill: "none", stroke: EDGE.weight, "stroke-width": 1.2, "marker-end": "url(#arr-weight)",
      }));
      parent.appendChild(ag);
    }
    return g;
  }

  // ---------------- 边绘制 ----------------
  function drawEdge(parent, a, b, tone, lv, dashed) {
    const acx = a.x + a.w / 2, acy = a.y + a.h / 2;
    const bcx = b.x + b.w / 2, bcy = b.y + b.h / 2;
    let d;
    if ((a.col || 0) === (b.col || 0) || a.col == null || b.col == null) {
      const ay = a.y + a.h, by = b.y;
      const my = (ay + by) / 2;
      d = `M ${acx} ${ay} C ${acx} ${my} ${bcx} ${my} ${bcx} ${by}`;
    } else if (b.col > a.col) {
      const sx = a.x + a.w, ex = b.x;
      const mx = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
    } else {
      const sx = a.x, ex = b.x + b.w;
      const mx = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
    }
    const g = el("g", { class: lv });
    const attrs = {
      d, fill: "none", stroke: EDGE[tone] || EDGE.default,
      "stroke-width": 1.5, "stroke-opacity": 0.78, "marker-end": `url(#arr-${tone || "default"})`,
    };
    if (dashed) attrs["stroke-dasharray"] = "5 4";
    g.appendChild(el("path", attrs));
    parent.appendChild(g);
    return g;
  }

  function chainEdges(parent, nodes, chains, extra, lv) {
    const m = {};
    nodes.forEach(n => { m[n.id] = n; });
    const seen = {};
    const one = (a, b, tone) => {
      if (!a || !b) return;
      const key = a.id + ">" + b.id;
      if (seen[key]) return;
      seen[key] = 1;
      drawEdge(parent, a, b, tone || "default", lv);
    };
    (chains || []).forEach(c => {
      for (let i = 0; i + 1 < c.length; i++) one(m[c[i]], m[c[i + 1]]);
    });
    (extra || []).forEach(e => one(m[e.from], m[e.to], e.tone));
  }

  // ---------------- 构建 ----------------
  function build(fw) {
    const d = MAP_DATA[fw];
    vp.innerHTML = "";
    world = el("g", { class: "world" });
    vp.appendChild(world);

    let maxCols = 1;
    d.layer.sections.forEach(s => { maxCols = Math.max(maxCols, s.ncols || 1); });
    maxCols = Math.max(maxCols, d.branch.ncols || 1, 1);
    const W = 40 + (maxCols - 1) * COLGAP + NODE_W + 14 + CHIP_W + 40;
    const centerX = W / 2;

    // ---------- 布局 ----------
    const preX = centerX - NODE_W / 2;
    const preTop = 30;
    const preH = d.pre.length * RH;

    // 侧支盒子：采样类放底部（post 旁），其余放顶部右侧
    const sideTopList = [], sideBottomList = [];
    d.side.forEach(s => {
      const t = (s.title || "").toLowerCase();
      if (t.includes("采样") || t.includes("sampl")) sideBottomList.push(s);
      else sideTopList.push(s);
    });

    const sideGap = 22;
    let sx = centerX + 260;
    let sideTopH = 0;
    const sideW = s => (s.nodes.some(n => n.wt) ? NODE_W + 14 + CHIP_W + 28 : NODE_W + 28);
    const sideTopLayout = sideTopList.map(s => {
      const rows = Math.max(...s.nodes.map(n => n.row)) + 1;
      const h = 58 + rows * RH + 16;
      const sw = sideW(s);
      const o = { s, x: sx, y: preTop, w: sw, h, rows };
      sx += sw + sideGap;
      sideTopH = Math.max(sideTopH, h);
      return o;
    });
    const topH = Math.max(preH, sideTopH);

    // 层容器
    const layerTop = preTop + topH + 44;
    const layerX = 20, layerW = W - 40;
    let cy = layerTop + 140;
    const secLayout = d.layer.sections.map(sec => {
      const rows = sec.rows || 1;
      const h = BAND_HEADER + rows * RH + 16;
      const bw = (sec.ncols - 1) * COLGAP + NODE_W + 14 + CHIP_W + 20;
      const o = { sec, x: layerX + 20, y: cy, w: bw, h, rows };
      cy += h + 16;
      return o;
    });
    const layerH = cy - layerTop + 8;

    // post 链
    const postTop = layerTop + layerH + 44;
    const postH = d.post.length * RH;

    let sideBottomH = 0;
    const sideBottomLayout = sideBottomList.map(s => {
      const rows = Math.max(...s.nodes.map(n => n.row)) + 1;
      const h = 58 + rows * RH + 16;
      const o = { s, x: centerX + 260, y: postTop, w: sideW(s), h, rows };
      sideBottomH = Math.max(sideBottomH, h);
      return o;
    });

    // 分支盒子（⑤ 框架特有）
    const branchTop = postTop + Math.max(postH, sideBottomH) + 44;
    const br = d.branch;
    const branchH = BAND_HEADER + (br.rows || 1) * RH + 16;
    const worldH = branchTop + branchH + 40;

    state.W = W;
    state.H = worldH;

    // ---------- defs ----------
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

    // ---------- 层容器（L0） ----------
    const layerG = el("g", { class: "lv0" });
    const lbox = el("rect", {
      x: layerX, y: layerTop, width: layerW, height: layerH, rx: 18,
      fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1.6,
    });
    lbox.setAttribute("data-bbox", `${layerX},${layerTop},${layerW},${layerH}`);
    lbox.style.cursor = "zoom-in";
    layerG.appendChild(lbox);
    const lfs = fitFont(d.layer.title, 48, layerW - 80, 22);
    const ltitle = el("text", {
      x: layerX + 30, y: layerTop + 76, "font-size": lfs, "font-weight": "700",
      fill: "#111827", "font-family": SANS,
    });
    ltitle.textContent = d.layer.title;
    layerG.appendChild(ltitle);
    const sfs = fitFont(d.layer.summary, 22, layerW - 80, 11);
    const lsum = el("text", {
      x: layerX + 30, y: layerTop + 112, "font-size": sfs, fill: "#6b7280",
      "font-family": SANS, class: "lv0only",
    });
    lsum.textContent = d.layer.summary;
    layerG.appendChild(lsum);
    world.appendChild(layerG);

    // ---------- 分节（L1） ----------
    secLayout.forEach(sl => {
      const sec = sl.sec;
      const g = el("g", { class: "lv1" });
      const rect = el("rect", {
        x: sl.x, y: sl.y, width: sl.w, height: sl.h, rx: 12,
        fill: "#f8fafc", stroke: "#cbd5e1", "stroke-width": 1.2, "stroke-dasharray": "6 4",
      });
      rect.setAttribute("data-bbox", `${sl.x},${sl.y},${sl.w},${sl.h}`);
      rect.style.cursor = "zoom-in";
      g.appendChild(rect);
      const tfs = fitFont(sec.title, 30, sl.w - 40, 14);
      const t = el("text", {
        x: sl.x + 18, y: sl.y + 38, "font-size": tfs, "font-weight": "700",
        fill: "#334155", "font-family": SANS,
      });
      t.textContent = sec.title;
      g.appendChild(t);
      const sfs2 = fitFont(sec.summary || "", 18, sl.w - 40, 9);
      const s = el("text", {
        x: sl.x + 18, y: sl.y + 64, "font-size": sfs2, fill: "#6b7280",
        "font-family": SANS, class: "lv1s",
      });
      s.textContent = sec.summary || "";
      g.appendChild(s);
      world.appendChild(g);

      // 节点（L2）
      const nodes = sec.nodes.map(n => Object.assign({}, n, {
        x: sl.x + (n.col || 0) * COLGAP,
        y: sl.y + BAND_HEADER + n.row * RH,
        w: NODE_W, h: NODE_H,
      }));
      chainEdges(world, nodes, sec.chains, sec.edges, "lv2");
      nodes.forEach(n => drawOp(world, n, n.x, n.y, "lv2"));
    });

    // ---------- 模型主干（L0） ----------
    const preNodes = d.pre.map((n, i) => Object.assign({}, n, { x: preX, y: preTop + i * RH, w: NODE_W, h: NODE_H, col: 0 }));
    const postNodes = d.post.map((n, i) => Object.assign({}, n, { x: preX, y: postTop + i * RH, w: NODE_W, h: NODE_H, col: 0 }));
    chainEdges(world, preNodes, [d.pre.map(n => n.id)], [], "lv0");
    chainEdges(world, postNodes, [d.post.map(n => n.id)], [], "lv0");
    preNodes.forEach(n => drawOp(world, n, n.x, n.y, "lv0", { big: true }));
    postNodes.forEach(n => drawOp(world, n, n.x, n.y, "lv0", { big: true }));

    // 连接：pre → 层容器 → post
    const topConn = el("g", { class: "lv0" });
    topConn.appendChild(el("path", {
      d: `M ${centerX} ${preTop + preH - (RH - NODE_H) / 2} L ${centerX} ${layerTop}`,
      fill: "none", stroke: EDGE.default, "stroke-width": 2,
      "stroke-opacity": 0.75, "marker-end": "url(#arr-default)",
    }));
    world.appendChild(topConn);
    const botConn = el("g", { class: "lv0" });
    botConn.appendChild(el("path", {
      d: `M ${centerX} ${layerTop + layerH} L ${centerX} ${postTop}`,
      fill: "none", stroke: EDGE.default, "stroke-width": 2,
      "stroke-opacity": 0.75, "marker-end": "url(#arr-default)",
    }));
    world.appendChild(botConn);

    // 分支盒（L0 + L2 内容）
    const bg = el("g", { class: "lv0" });
    const brect = el("rect", {
      x: layerX, y: branchTop, width: W - 40, height: branchH, rx: 16,
      fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1.4,
    });
    brect.setAttribute("data-bbox", `${layerX},${branchTop},${W - 40},${branchH}`);
    brect.style.cursor = "zoom-in";
    bg.appendChild(brect);
    const bfs = fitFont(br.title, 30, W - 80, 14);
    const bt = el("text", {
      x: layerX + 24, y: branchTop + 38, "font-size": bfs, "font-weight": "700",
      fill: "#334155", "font-family": SANS,
    });
    bt.textContent = br.title;
    bg.appendChild(bt);
    world.appendChild(bg);
    // 分支盒的节点/边（L2）
    const bnodes = br.nodes.map(n => Object.assign({}, n, {
      x: layerX + 20 + (n.col || 0) * COLGAP,
      y: branchTop + BAND_HEADER + n.row * RH,
      w: NODE_W, h: NODE_H,
    }));
    chainEdges(world, bnodes, br.chains, br.edges, "lv2");
    bnodes.forEach(n => drawOp(world, n, n.x, n.y, "lv2"));
    // 层容器 → 分支盒（虚线）
    const bconn = el("g", { class: "lv0" });
    bconn.appendChild(el("path", {
      d: `M ${layerX + layerW - 120} ${layerTop + layerH} L ${layerX + layerW - 120} ${branchTop}`,
      fill: "none", stroke: EDGE.special, "stroke-width": 1.8, "stroke-dasharray": "6 4",
      "stroke-opacity": 0.8, "marker-end": "url(#arr-special)",
    }));
    world.appendChild(bconn);

    // 侧支盒（顶部右侧 / 底部右侧）
    const drawSide = (sl, bottom) => {
      const s = sl.s;
      const g = el("g", { class: "lv0" });
      const rect = el("rect", {
        x: sl.x, y: sl.y, width: sl.w, height: sl.h, rx: 12,
        fill: "#f8fafc", stroke: "#cbd5e1", "stroke-width": 1.2, "stroke-dasharray": "5 4",
      });
      rect.setAttribute("data-bbox", `${sl.x},${sl.y},${sl.w},${sl.h}`);
      rect.style.cursor = "zoom-in";
      g.appendChild(rect);
      const tfs2 = fitFont(s.title || "侧支", 22, sl.w - 20, 11);
      const t = el("text", {
        x: sl.x + 14, y: sl.y + 32, "font-size": tfs2, "font-weight": "700",
        fill: "#475569", "font-family": SANS,
      });
      t.textContent = s.title || "侧支";
      g.appendChild(t);
      world.appendChild(g);
      const nodes = s.nodes.map((n, i) => Object.assign({}, n, {
        x: sl.x + 14, y: sl.y + 58 + i * RH, w: NODE_W, h: NODE_H, col: 0,
      }));
      chainEdges(world, nodes, s.chains, [], "lv2");
      nodes.forEach(n => drawOp(world, n, n.x, n.y, "lv2"));

      // 虚线连接
      const cg = el("g", { class: "lv0" });
      let d;
      if (!bottom) {
        const ttl = (s.title || "").toLowerCase();
        if (ttl.includes("engram")) {
          const src = preNodes[Math.min(1, preNodes.length - 1)];
          d = `M ${src.x + NODE_W} ${src.y + NODE_H / 2} C ${src.x + NODE_W + 40} ${src.y + NODE_H / 2}, ${sl.x - 40} ${sl.y + 40}, ${sl.x} ${sl.y + 40}`;
        } else {
          // 框架/草稿链：从层容器顶部右侧连过来
          d = `M ${layerX + layerW - 200} ${layerTop} C ${layerX + layerW - 200} ${sl.y + sl.h + 30}, ${sl.x + sl.w / 2} ${sl.y + sl.h + 30}, ${sl.x + sl.w / 2} ${sl.y + sl.h}`;
        }
      } else {
        const src = postNodes[postNodes.length - 1];
        d = `M ${src.x + NODE_W} ${src.y + NODE_H / 2} C ${src.x + NODE_W + 40} ${src.y + NODE_H / 2}, ${sl.x - 40} ${sl.y + 40}, ${sl.x} ${sl.y + 40}`;
      }
      cg.appendChild(el("path", {
        d, fill: "none", stroke: EDGE.special, "stroke-width": 1.5, "stroke-dasharray": "5 4",
        "stroke-opacity": 0.7, "marker-end": "url(#arr-special)",
      }));
      world.appendChild(cg);
    };
    sideTopLayout.forEach(sl => drawSide(sl, false));
    sideBottomLayout.forEach(sl => drawSide(sl, true));

    apply();
    fitWidth();
  }

  // ---------------- 视图控制 ----------------
  function apply() {
    if (!world) return;
    world.setAttribute("transform", `translate(${state.tx},${state.ty}) scale(${state.k})`);
    const show1 = state.k >= LOD1;
    const show2 = state.k >= LOD2;
    const showS = state.k >= SUMK;
    world.querySelectorAll(".lv1").forEach(e => { e.style.display = show1 ? "" : "none"; });
    world.querySelectorAll(".lv2").forEach(e => { e.style.display = show2 ? "" : "none"; });
    world.querySelectorAll(".lv1s").forEach(e => { e.style.display = showS ? "" : "none"; });
    world.querySelectorAll(".lv0only").forEach(e => { e.style.display = show1 ? "none" : ""; });
    const zl = document.getElementById("zoomLabel");
    if (zl) zl.textContent = Math.round(state.k * 100) + "%";
  }
  function fit() {
    // 适应窗口：整张图都可见
    const vw = vp.clientWidth, vh = vp.clientHeight;
    const k = Math.min(vw / state.W, vh / state.H) * 0.98;
    state.k = k;
    state.tx = (vw - state.W * k) / 2;
    state.ty = (vh - state.H * k) / 2;
    apply();
  }
  function fitWidth() {
    // 默认：按宽度适配、顶部对齐（可读），向下平移看剩余
    const vw = vp.clientWidth;
    const k = Math.min(vw / state.W, 0.85);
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
    const t0 = performance.now(), dur = 300;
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

    window.addEventListener("resize", () => { if (state.k <= LOD1) fit(); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
