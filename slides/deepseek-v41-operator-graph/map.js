/* DeepSeek-V4.1-Flash 算子调用总图 · 可缩放渲染器
 *  - 滚轮 / 按钮缩放，拖拽平移
 *  - 点击方框局部放大（点击 → 适配该区域）
 *  - 语义缩放（LOD）：缩小时只显示大结构；放大后显示子块；再放大显示具体算子
 *  - GEMM 标注：实线箭头 = 激活值（上一步计算结果）来源；虚线框 W = 权重矩阵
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

  // 布局常量
  const WORLD_W = 1460;
  const LAYER_X = 20, LAYER_W = 1420, LAYER_Y = 360;
  const ROW0 = 236, RH = 58, NODE_H = 44, NODE_W = 210;
  const COLX = [60, 540, 1020];
  const MODEL_W = 320, MODEL_H = 64, MODEL_X = (WORLD_W - MODEL_W) / 2;
  const CHIP_W = 168, CHIP_H = 34;
  const BRANCH_X = 1040, BRANCH_W = 280, BRANCH_H = 56;

  const LOD1 = 0.19, LOD2 = 0.62;

  let vp = null, world = null;
  const state = { fw: "vllm", k: 1, tx: 0, ty: 0, W: WORLD_W, H: 1000 };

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
        const gh = Math.min(15, h * 0.34);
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
        return `M ${cx} ${y} L ${x + w} ${y + h} L ${x} ${y + h} Z`;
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

  // ---------------- 绘制辅助 ----------------
  function drawNode(parent, o, lvClass) {
    const g = el("g", { class: "gnode " + lvClass });
    const col = SHAPES[o.kind] || SHAPES.ops;
    g.appendChild(el("path", {
      d: shapePath(o.kind, o._x, o._y, o._w, o._h),
      fill: col.fill, stroke: col.stroke, "stroke-width": o.kind === "attn" ? 1.8 : 1.5,
    }));
    if (o.kind === "comm") {
      g.appendChild(el("rect", {
        x: o._x + 5, y: o._y + 5, width: o._w - 10, height: o._h - 10, rx: 8,
        fill: "none", stroke: col.stroke, "stroke-width": 1, "stroke-opacity": 0.55,
      }));
    }
    const cx = o._x + o._w / 2, cy = o._y + o._h / 2;
    const maxW = o._w - 26;
    const fs1 = fitFont(o.label, 13.5, maxW, 8.5);
    const t1 = el("text", {
      x: cx, y: o.sub ? cy - 4 : cy + 4, "text-anchor": "middle",
      "font-size": fs1, "font-weight": "600", fill: "#111827", "font-family": SANS,
    });
    t1.textContent = o.label;
    g.appendChild(t1);
    if (o.sub) {
      const fs2 = fitFont(o.sub, 10, maxW, 7);
      const t2 = el("text", {
        x: cx, y: cy + 12.5, "text-anchor": "middle", "font-size": fs2,
        fill: "#6b7280", "font-family": MONO,
      });
      t2.textContent = o.sub;
      g.appendChild(t2);
    }
    if (o.tag) {
      const t3 = el("text", {
        x: o._x + o._w - 8, y: o._y + 12, "text-anchor": "end",
        "font-size": "9", fill: "#b45309", "font-weight": "600",
      });
      t3.textContent = o.tag;
      g.appendChild(t3);
    }
    g.setAttribute("data-bbox", `${o._x},${o._y},${o._w},${o._h}`);
    parent.appendChild(g);
    return g;
  }

  function drawEdge(parent, a, b, e, lvClass, labelFont) {
    const acx = a._x + a._w / 2, acy = a._y + a._h / 2;
    const bcx = b._x + b._w / 2, bcy = b._y + b._h / 2;
    const acol = a.col || 0, bcol = b.col || 0;
    let d, lx, ly;
    if (acol === bcol) {
      const ay = a._y + a._h, by = b._y;
      const midY = (ay + by) / 2;
      d = `M ${acx} ${ay} C ${acx} ${midY} ${bcx} ${midY} ${bcx} ${by}`;
      lx = (acx + bcx) / 2; ly = midY;
    } else if (bcol > acol) {
      const sx = a._x + a._w, ex = b._x;
      const midX = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${midX} ${acy} ${midX} ${bcy} ${ex} ${bcy}`;
      lx = midX; ly = (acy + bcy) / 2;
    } else {
      const sx = a._x, ex = b._x + b._w;
      const midX = (sx + ex) / 2;
      d = `M ${sx} ${acy} C ${midX} ${acy} ${midX} ${bcy} ${ex} ${bcy}`;
      lx = midX; ly = (acy + bcy) / 2;
    }
    const tone = e.tone || "default";
    const g = el("g", { class: lvClass });
    g.appendChild(el("path", {
      d, fill: "none", stroke: EDGE[tone] || EDGE.default,
      "stroke-width": 1.5, "stroke-opacity": 0.8, "marker-end": `url(#arr-${tone})`,
    }));
    if (e.label) {
      const fs = labelFont || 10.5;
      const tw = textWidth(e.label, fs);
      g.appendChild(el("rect", {
        x: lx - tw / 2 - 5, y: ly - 8, width: tw + 10, height: 16, rx: 8,
        fill: "#ffffff", stroke: "#e5e7eb", "stroke-width": 1, opacity: 0.96,
      }));
      const t = el("text", {
        x: lx, y: ly + 3.6, "text-anchor": "middle", "font-size": fs,
        fill: "#64748b", "font-family": MONO,
      });
      t.textContent = e.label;
      g.appendChild(t);
    }
    parent.appendChild(g);
    return g;
  }

  function drawChip(parent, x, y, w, name, shape, lvClass) {
    const g = el("g", { class: lvClass });
    g.appendChild(el("rect", {
      x, y, width: w, height: CHIP_H, rx: 8, fill: "#fbfbff",
      stroke: "#a5b4fc", "stroke-width": 1.2, "stroke-dasharray": "4 3",
    }));
    const nm = "W  " + name;
    const fs = fitFont(nm, 11.5, w - 14, 6.5);
    const t1 = el("text", { x: x + 7, y: y + 14, "font-size": fs, fill: "#4338ca", "font-weight": "600", "font-family": MONO });
    t1.textContent = nm;
    g.appendChild(t1);
    const t2 = el("text", { x: x + 7, y: y + 27, "font-size": "9.5", fill: "#6b7280", "font-family": MONO });
    t2.textContent = shape;
    g.appendChild(t2);
    parent.appendChild(g);
    return g;
  }

  // ---------------- 构建 ----------------
  function build(fw) {
    const data = MAP_DATA[fw];
    vp.innerHTML = "";
    world = el("g", { class: "world" });
    vp.appendChild(world);
    state.world = world;

    const layerData = data.layer;
    const ops = layerData.ops.map(o => Object.assign({}, o));
    const maxRow = Math.max(...ops.map(o => o.row));
    const rows = maxRow + 1;
    const layerH = ROW0 + rows * RH + 40;
    const layerBottom = LAYER_Y + layerH;

    // ---- 模型级节点几何 ----
    const layerIdx = data.model.nodes.findIndex(n => n.id === "layer");
    const pre = data.model.nodes.slice(0, layerIdx);
    const rest = data.model.nodes.slice(layerIdx + 1);
    const post = rest.filter(n => !n.branch);
    const branch = rest.filter(n => n.branch);
    const postY0 = layerBottom + 56;

    const mNodes = [];
    pre.forEach((n, i) => mNodes.push(Object.assign({}, n, { _x: MODEL_X, _y: 10 + i * 116, _w: MODEL_W, _h: MODEL_H, lv: 0 })));
    post.forEach((n, i) => mNodes.push(Object.assign({}, n, { _x: MODEL_X, _y: postY0 + i * 116, _w: MODEL_W, _h: MODEL_H, lv: 0 })));
    branch.forEach((n, i) => mNodes.push(Object.assign({}, n, { _x: BRANCH_X, _y: postY0 + i * 116, _w: BRANCH_W, _h: BRANCH_H, lv: 0 })));
    const layerBox = { id: "layer", _x: LAYER_X, _y: LAYER_Y, _w: LAYER_W, _h: layerH, lv: 0, col: 0 };
    const worldH = postY0 + Math.max(post.length - 1, 0) * 116 + MODEL_H + 40;
    state.W = WORLD_W;
    state.H = worldH;

    // ---- defs ----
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

    // ---- 层容器（L0） ----
    const layerG = el("g", { class: "lv0" });
    const lbox = el("rect", {
      x: LAYER_X, y: LAYER_Y, width: LAYER_W, height: layerH, rx: 16,
      fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1.4,
    });
    lbox.setAttribute("data-bbox", `${LAYER_X},${LAYER_Y},${LAYER_W},${layerH}`);
    lbox.style.cursor = "zoom-in";
    layerG.appendChild(lbox);
    const lfs = fitFont(layerData.title, 76, LAYER_W - 60, 28);
    const ltitle = el("text", { x: LAYER_X + 24, y: LAYER_Y + 78, "font-size": lfs, "font-weight": "700", fill: "#111827", "font-family": SANS });
    ltitle.textContent = layerData.title;
    layerG.appendChild(ltitle);
    const sfs = fitFont(layerData.summary, 28, LAYER_W - 60, 13);
    const lsum = el("text", { x: LAYER_X + 24, y: LAYER_Y + 126, "font-size": sfs, fill: "#6b7280", "font-family": SANS, class: "lv0only" });
    lsum.textContent = layerData.summary;
    layerG.appendChild(lsum);
    world.appendChild(layerG);

    // ---- 子块（L1） ----
    const subBoxes = layerData.subBoxes.map(sb => {
      const x0 = COLX[sb.cols[0]] - 16;
      let x1 = COLX[sb.cols[1]] + NODE_W + 16;
      // 若该列有 GEMM（带权重芯片），把芯片也算进子块
      const hasChip = ops.some(o => o.col === sb.cols[1] && o.w && typeof o.w === "object");
      if (hasChip) x1 += CHIP_W + 16;
      const rowY = r => LAYER_Y + ROW0 + r * RH;
      const y0 = rowY(sb.rows[0]) - 84;
      const y1 = rowY(sb.rows[1]) + NODE_H + 16;
      return Object.assign({}, sb, { _x: x0, _y: y0, _w: x1 - x0, _h: y1 - y0 });
    });

    subBoxes.forEach(sb => {
      const g = el("g", { class: "lv1" });
      const rect = el("rect", {
        x: sb._x, y: sb._y, width: sb._w, height: sb._h, rx: 12,
        fill: "#f8fafc", stroke: "#cbd5e1", "stroke-width": 1.2, "stroke-dasharray": "6 4",
      });
      rect.setAttribute("data-bbox", `${sb._x},${sb._y},${sb._w},${sb._h}`);
      rect.style.cursor = "zoom-in";
      g.appendChild(rect);
      const tfs = fitFont(sb.title, 40, sb._w - 40, 16);
      const t = el("text", { x: sb._x + 18, y: sb._y + 34, "font-size": tfs, "font-weight": "700", fill: "#334155", "font-family": SANS });
      t.textContent = sb.title;
      g.appendChild(t);
      const sfs2 = fitFont(sb.summary, 24, sb._w - 40, 11);
      const s = el("text", { x: sb._x + 18, y: sb._y + 68, "font-size": sfs2, fill: "#6b7280", "font-family": SANS, class: "lv1only" });
      s.textContent = sb.summary;
      g.appendChild(s);
      world.appendChild(g);
    });

    // ---- 模型级边（L0） ----
    const mMap = {};
    mNodes.forEach(n => { mMap[n.id] = n; });
    mMap.layer = layerBox;
    (data.model.edges || []).forEach(e => {
      const a = mMap[e.from], b = mMap[e.to];
      if (!a || !b) return;
      const g = el("g", { class: "lv0" });
      let d, lx, ly;
      if (b.branch) {
        const sx = a._x + a._w - 80, sy = a._y + a._h;
        const ex = b._x + b._w / 2, ey = b._y;
        const my = (sy + ey) / 2;
        d = `M ${sx} ${sy} C ${sx} ${my} ${ex} ${my} ${ex} ${ey}`;
        lx = (sx + ex) / 2; ly = my;
      } else {
        const ax = a._x + a._w / 2, ay = a._y + a._h;
        const bx = b._x + b._w / 2, by = b._y;
        const my = (ay + by) / 2;
        d = `M ${ax} ${ay} C ${ax} ${my} ${bx} ${my} ${bx} ${by}`;
        lx = (ax + bx) / 2; ly = my;
      }
      const tone = e.tone || "default";
      g.appendChild(el("path", {
        d, fill: "none", stroke: EDGE[tone] || EDGE.default, "stroke-width": 2,
        "stroke-opacity": 0.75, "marker-end": `url(#arr-${tone})`,
      }));
      if (e.label) {
        const fs = 20;
        const tw = textWidth(e.label, fs);
        g.appendChild(el("rect", {
          x: lx - tw / 2 - 7, y: ly - 14, width: tw + 14, height: 28, rx: 12,
          fill: "#ffffff", stroke: "#e5e7eb", "stroke-width": 1, opacity: 0.96,
        }));
        const t = el("text", { x: lx, y: ly + 7, "text-anchor": "middle", "font-size": fs, fill: "#64748b", "font-family": MONO });
        t.textContent = e.label;
        g.appendChild(t);
      }
      world.appendChild(g);
    });

    // ---- 模型级节点（L0） ----
    mNodes.forEach(n => {
      if (n.kind === "container") return;
      const g = el("g", { class: "lv0 gnode" });
      const col = SHAPES[n.kind] || SHAPES.ops;
      g.appendChild(el("path", {
        d: shapePath(n.kind, n._x, n._y, n._w, n._h),
        fill: col.fill, stroke: col.stroke, "stroke-width": 2,
      }));
      const cx = n._x + n._w / 2, cy = n._y + n._h / 2;
      const mfs = fitFont(n.label, 44, n._w - 30, 16);
      const t1 = el("text", {
        x: cx, y: n.sub ? cy - 6 : cy + 6, "text-anchor": "middle",
        "font-size": mfs, "font-weight": "600", fill: "#111827", "font-family": SANS,
      });
      t1.textContent = n.label;
      g.appendChild(t1);
      if (n.sub) {
        const sfs3 = fitFont(n.sub, 20, n._w - 24, 11);
        const t2 = el("text", { x: cx, y: cy + 20, "text-anchor": "middle", "font-size": sfs3, fill: "#6b7280", "font-family": MONO });
        t2.textContent = n.sub;
        g.appendChild(t2);
      }
      g.setAttribute("data-bbox", `${n._x},${n._y},${n._w},${n._h}`);
      g.style.cursor = "zoom-in";
      world.appendChild(g);
      // 模型级 GEMM 的权重芯片（L0）
      if (n.w) {
        const chipX = n._x + n._w + 16, chipY = n._y + (n._h - CHIP_H) / 2;
        const cg = drawChip(world, chipX, chipY, CHIP_W, n.w.name, n.w.shape, "lv0");
        world.appendChild(cg);
        const ag = el("g", { class: "lv0" });
        ag.appendChild(el("path", {
          d: `M ${chipX} ${chipY + CHIP_H / 2} L ${n._x + n._w} ${n._y + n._h / 2}`,
          fill: "none", stroke: EDGE.weight, "stroke-width": 1.4, "marker-end": "url(#arr-weight)",
        }));
        world.appendChild(ag);
      }
    });

    // ---- 细算子（L2） ----
    const opMap = {};
    ops.forEach(o => {
      o._x = COLX[o.col] + (o.dx || 0);
      o._y = LAYER_Y + ROW0 + o.row * RH;
      o._w = (typeof o.w === "number") ? o.w : NODE_W;
      o._h = NODE_H;
      opMap[o.id] = o;
    });

    // 细边
    (layerData.edges || []).forEach(e => {
      const a = opMap[e.from], b = opMap[e.to];
      if (!a || !b) return;
      const acx = a._x + a._w / 2, acy = a._y + a._h / 2;
      const bcx = b._x + b._w / 2, bcy = b._y + b._h / 2;
      let d, lx, ly;
      if (a.col === b.col) {
        const ay = a._y + a._h, by = b._y;
        const my = (ay + by) / 2;
        d = `M ${acx} ${ay} C ${acx} ${my} ${bcx} ${my} ${bcx} ${by}`;
        lx = (acx + bcx) / 2; ly = my;
      } else if (b.col > a.col) {
        const sx = a._x + a._w, ex = b._x;
        const mx = (sx + ex) / 2;
        d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
        lx = mx; ly = (acy + bcy) / 2;
      } else {
        const sx = a._x, ex = b._x + b._w;
        const mx = (sx + ex) / 2;
        d = `M ${sx} ${acy} C ${mx} ${acy} ${mx} ${bcy} ${ex} ${bcy}`;
        lx = mx; ly = (acy + bcy) / 2;
      }
      const tone = e.tone || "default";
      const g = el("g", { class: "lv2" });
      g.appendChild(el("path", {
        d, fill: "none", stroke: EDGE[tone] || EDGE.default,
        "stroke-width": 1.5, "stroke-opacity": 0.8, "marker-end": `url(#arr-${tone})`,
      }));
      if (e.label) {
        const fs = 11;
        const tw = textWidth(e.label, fs);
        g.appendChild(el("rect", {
          x: lx - tw / 2 - 5, y: ly - 8, width: tw + 10, height: 16, rx: 8,
          fill: "#ffffff", stroke: "#e5e7eb", "stroke-width": 1, opacity: 0.96,
        }));
        const t = el("text", { x: lx, y: ly + 3.6, "text-anchor": "middle", "font-size": fs, fill: "#64748b", "font-family": MONO });
        t.textContent = e.label;
        g.appendChild(t);
      }
      world.appendChild(g);
    });

    // 细节点
    ops.forEach(o => {
      const g = drawNode(world, o, "lv2");
      g.style.cursor = "zoom-in";
      // 权重芯片
      if (o.w && typeof o.w === "object") {
        const chipX = o._x + o._w + 14, chipY = o._y + (NODE_H - CHIP_H) / 2;
        const cg = drawChip(world, chipX, chipY, CHIP_W, o.w.name, o.w.shape, "lv2");
        world.appendChild(cg);
        const ag = el("g", { class: "lv2" });
        ag.appendChild(el("path", {
          d: `M ${chipX} ${chipY + CHIP_H / 2} L ${o._x + o._w} ${o._y + o._h / 2}`,
          fill: "none", stroke: EDGE.weight, "stroke-width": 1.4, "marker-end": "url(#arr-weight)",
        }));
        world.appendChild(ag);
      }
    });

    apply();
    fit();
  }

  // ---------------- 视图控制 ----------------
  function apply() {
    if (!world) return;
    world.setAttribute("transform", `translate(${state.tx},${state.ty}) scale(${state.k})`);
    const show1 = state.k >= LOD1;
    const show2 = state.k >= LOD2;
    world.querySelectorAll(".lv1").forEach(e => { e.style.display = show1 ? "" : "none"; });
    world.querySelectorAll(".lv2").forEach(e => { e.style.display = show2 ? "" : "none"; });
    world.querySelectorAll(".lv1only").forEach(e => { e.style.display = (show1 && !show2) ? "" : "none"; });
    world.querySelectorAll(".lv0only").forEach(e => { e.style.display = show1 ? "none" : ""; });
    const zl = document.getElementById("zoomLabel");
    if (zl) zl.textContent = Math.round(state.k * 100) + "%";
  }

  function fit() {
    const vw = vp.clientWidth, vh = vp.clientHeight;
    const k = Math.min(vw / state.W, vh / state.H) * 0.98;
    state.k = k;
    state.tx = (vw - state.W * k) / 2;
    state.ty = (vh - state.H * k) / 2;
    apply();
  }

  function zoomAt(factor, cx, cy) {
    const k2 = Math.max(0.15, Math.min(3.5, state.k * factor));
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
    const k = Math.max(0.15, Math.min(3.0, Math.min(vw / (bw + pad * 2), vh / (bh + pad * 2))));
    const tx = (vw - bw * k) / 2 - bx * k;
    const ty = (vh - bh * k) / 2 - by * k;
    animateTo(k, tx, ty);
  }

  let anim = null;
  function animateTo(k, tx, ty) {
    if (anim) cancelAnimationFrame(anim);
    const k0 = state.k, tx0 = state.tx, ty0 = state.ty;
    const t0 = performance.now(), dur = 320;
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

    // 调试：?zoom=0.7 强制缩放（便于验证 LOD 阈值）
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
      const k = 1;
      state.k = k;
      state.tx = (vp.clientWidth - state.W * k) / 2;
      state.ty = (vp.clientHeight - state.H * k) / 2;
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

    // 键盘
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
