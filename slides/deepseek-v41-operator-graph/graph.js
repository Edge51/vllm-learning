/* DeepSeek-V4.1-Flash 算子数据流图渲染器（浅色学术风）
 *
 * 形状约定：
 *   gemm    = 上宽下窄的梯形，顶部中央 V 形缺口（矩阵乘）
 *   norm    = 圆角矩形（RMSNorm）
 *   rope    = 六边形（RoPE / 位置编码）
 *   quant   = 平行四边形（量化 / cast）
 *   softmax = 胶囊形（softmax / 归一）
 *   topk    = 菱形（topk / argmax / 路由）
 *   add     = 胶囊形（残差 / 加权合并）
 *   cache   = 圆柱（KV cache 读写）
 *   comm    = 双线圆角矩形（集合通信 / dispatch / combine）
 *   attn    = 粗边圆角矩形（注意力 kernel）
 *   act     = 三角形（silu / swiglu 激活）
 *   io      = 圆角矩形（输入输出）
 *   ops     = 圆角矩形（其他点算子）
 */
(function () {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";
  const MONO = "'SF Mono','JetBrains Mono',Consolas,'Liberation Mono',monospace";

  const W = 200, H = 46, DGAP = 102, COLGAP = 286, X0 = 40;

  // 节点配色：淡底 + 深色描边（一个颜色家族一种算子类别）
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

  // 边的语义色
  const EDGE = {
    default: "#94a3b8",
    kv:      "#8b5cf6",
    expert:  "#10b981",
    shared:  "#f59e0b",
    special: "#f59e0b",
  };
  // 兼容旧数据里的颜色写法
  const LEGACY = {
    "#bc8cff": "kv", "#6e40c9": "kv",
    "#3fb950": "expert", "#9a6700": "shared", "#d29922": "special",
  };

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

  // 节点轮廓
  function shapePath(shape, x, y, w, h) {
    const cx = x + w / 2, cy = y + h / 2;
    switch (shape) {
      case "gemm": {
        // 上宽下窄梯形，顶部中央 V 形缺口（缺口在中上部，朝下）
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
        return rounded(x, y, w, h, h / 2);   // 胶囊形
      default:
        return rounded(x, y, w, h, 10);
    }
  }

  // 估算文本宽度（无 canvas 依赖）
  function textWidth(s, size) {
    let w = 0;
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (c > 0x2e80) w += size;            // CJK
      else if (c > 0x2000) w += size * 0.7; // 标点/符号
      else w += size * 0.56;
    }
    return w;
  }

  function fitFont(s, base, maxW, min) {
    let fs = base;
    while (fs > min && textWidth(s, fs) > maxW) fs -= 0.5;
    return fs;
  }

  let tipEl = null;
  function showTip(ev, n) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.style.cssText = "position:fixed;z-index:999;display:none;max-width:340px;padding:10px 12px;" +
        "border-radius:10px;background:#fff;border:1px solid #cbd5e1;box-shadow:0 12px 32px rgba(15,23,42,.18);" +
        "font-size:12px;color:#1f2328;line-height:1.55;pointer-events:none;";
      document.body.appendChild(tipEl);
    }
    tipEl.innerHTML = "";
    const t1 = document.createElement("div");
    t1.style.cssText = "font-weight:700;font-size:13px;";
    t1.textContent = n.label;
    tipEl.appendChild(t1);
    if (n.sub) {
      const s = document.createElement("div");
      s.style.cssText = "color:#6b7280;font-family:" + MONO + ";font-size:11px;margin-top:3px;";
      s.textContent = n.sub;
      tipEl.appendChild(s);
    }
    if (n.tag) {
      const s = document.createElement("div");
      s.style.cssText = "color:#b45309;font-size:11px;margin-top:3px;";
      s.textContent = "标签：" + n.tag;
      tipEl.appendChild(s);
    }
    if (n.k) {
      const s = document.createElement("div");
      s.style.cssText = "color:#6b7280;font-size:11px;margin-top:3px;";
      s.textContent = "kernel：" + n.k;
      tipEl.appendChild(s);
    }
    tipEl.style.display = "block";
    const r = tipEl.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 12;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 12;
    tipEl.style.left = x + "px";
    tipEl.style.top = y + "px";
  }
  function hideTip() { if (tipEl) tipEl.style.display = "none"; }

  function edgeTone(e) {
    if (e.tone) return e.tone;
    if (e.color && LEGACY[e.color]) return LEGACY[e.color];
    return "default";
  }

  window.renderGraph = function (root, spec) {
    const colTitles = spec.colTitles || null;
    const y0 = colTitles ? 108 : 86;

    const nodes = spec.nodes.map(n => Object.assign({}, n));
    nodes.forEach(n => {
      n._w = n.w || W;
      n._h = n.h || H;
      n._x = X0 + (n.col || 0) * COLGAP + (n.dx || 0);
      n._y = y0 + (n.layer || 0) * DGAP + (n.dy || 0);
    });
    const byId = {};
    nodes.forEach(n => { byId[n.id] = n; });

    const maxLayer = Math.max(...nodes.map(n => n.layer || 0));
    const maxCol = Math.max(...nodes.map(n => n.col || 0));
    const maxRight = Math.max(...nodes.map(n => n._x + n._w));
    // 画布宽度 = max(节点占宽, 标题宽, 副标题宽)，并把节点块水平居中
    const svgW = Math.max(
      maxRight + 48,
      spec.title ? textWidth(spec.title, 16) + 80 : 0,
      spec.subtitle ? textWidth(spec.subtitle, 11.5) + 80 : 0,
      380
    );
    const shift = Math.max(0, (svgW - (X0 + maxRight)) / 2);
    nodes.forEach(n => { n._x += shift; });
    const colShift = shift;
    const svgH = y0 + maxLayer * DGAP + H + 44;

    const svg = el("svg", { width: svgW, height: svgH, viewBox: `0 0 ${svgW} ${svgH}` });
    svg.style.background = "#ffffff";
    svg.style.display = "block";

    // 悬停效果
    const styleEl = el("style", {});
    styleEl.textContent = ".gnode{cursor:default}.gnode path{transition:stroke-width .12s}.gnode:hover path{stroke-width:2.6}";
    svg.appendChild(styleEl);

    // arrow markers
    const defs = el("defs", {});
    Object.keys(EDGE).forEach(tone => {
      const m = el("marker", {
        id: "arr-" + tone, viewBox: "0 0 10 10", refX: "9", refY: "5",
        markerWidth: "6.5", markerHeight: "6.5", orient: "auto-start-reverse",
      });
      m.appendChild(el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: EDGE[tone] }));
      defs.appendChild(m);
    });
    svg.appendChild(defs);

    // 标题（居中）
    if (spec.title) {
      const t = el("text", { x: svgW / 2, y: 28, "text-anchor": "middle", "font-size": "16",
        "font-weight": "700", fill: "#111827", "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif" });
      t.textContent = spec.title;
      svg.appendChild(t);
    }
    if (spec.subtitle) {
      const t = el("text", { x: svgW / 2, y: 49, "text-anchor": "middle", "font-size": "11.5",
        fill: "#6b7280", "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif" });
      t.textContent = spec.subtitle;
      svg.appendChild(t);
    }

    // 列标题 + 列背景（列 ≥ 1 的分组）
    if (colTitles) {
      colTitles.forEach((title, col) => {
        if (!title) return;
        const cx = colShift + X0 + col * COLGAP + W / 2;
        const t = el("text", { x: cx, y: 80, "text-anchor": "middle", "font-size": "11.5",
          "font-weight": "600", fill: "#475569",
          "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif" });
        t.textContent = title;
        svg.appendChild(t);
      });
      // 列背景框（col>=1 且有列标题时）
      for (let col = 1; col <= maxCol; col++) {
        const ns = nodes.filter(n => (n.col || 0) === col);
        if (!ns.length) continue;
        const minY = Math.min(...ns.map(n => n._y)) - 16;
        const maxY = Math.max(...ns.map(n => n._y + n._h)) + 16;
        const minX = Math.min(...ns.map(n => n._x)) - 16;
        const maxX = Math.max(...ns.map(n => n._x + n._w)) + 16;
        const rect = el("rect", { x: minX, y: minY, width: maxX - minX, height: maxY - minY,
          rx: 14, fill: "#f8fafc", stroke: "#e2e8f0", "stroke-width": 1, "stroke-dasharray": "4 4" });
        svg.appendChild(rect);
      }
    }

    // ---------- 边 ----------
    (spec.edges || []).forEach(e => {
      const a = byId[e.from], b = byId[e.to];
      if (!a || !b) return;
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
      const tone = edgeTone(e);
      svg.appendChild(el("path", {
        d, fill: "none", stroke: EDGE[tone] || EDGE.default,
        "stroke-width": 1.5, "stroke-opacity": 0.8,
        "marker-end": `url(#arr-${tone})`,
      }));
      if (e.label) {
        const fs = 10.5;
        const tw = textWidth(e.label, fs);
        svg.appendChild(el("rect", {
          x: lx - tw / 2 - 5, y: ly - 8, width: tw + 10, height: 16, rx: 8,
          fill: "#ffffff", stroke: "#e5e7eb", "stroke-width": 1, opacity: 0.96,
        }));
        const t = el("text", {
          x: lx, y: ly + 3.6, "text-anchor": "middle", "font-size": fs,
          fill: "#64748b", "font-family": MONO,
        });
        t.textContent = e.label;
        svg.appendChild(t);
      }
    });

    // ---------- 节点 ----------
    nodes.forEach(n => {
      const col = SHAPES[n.shape] || SHAPES.ops;
      const g = el("g", { class: "gnode", "data-id": n.id });

      g.appendChild(el("path", {
        d: shapePath(n.shape || "ops", n._x, n._y, n._w, n._h),
        fill: col.fill, stroke: col.stroke, "stroke-width": n.shape === "attn" ? 1.8 : 1.5,
      }));
      if (n.shape === "comm") {
        g.appendChild(el("rect", {
          x: n._x + 5, y: n._y + 5, width: n._w - 10, height: n._h - 10, rx: 8,
          fill: "none", stroke: col.stroke, "stroke-width": 1, "stroke-opacity": 0.55,
        }));
      }

      const cx = n._x + n._w / 2;
      const cy = n._y + n._h / 2;
      const maxW = n._w - 26;
      const hasSub = !!n.sub;

      const fs1 = fitFont(n.label, 12.5, maxW, 9);
      const t1 = el("text", {
        x: cx, y: hasSub ? cy - 4 : cy + 4, "text-anchor": "middle",
        "font-size": fs1, "font-weight": "600", fill: "#111827",
        "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif",
      });
      t1.textContent = n.label;
      g.appendChild(t1);

      if (hasSub) {
        const fs2 = fitFont(n.sub, 9.5, maxW, 7.5);
        const t2 = el("text", {
          x: cx, y: cy + 12.5, "text-anchor": "middle", "font-size": fs2,
          fill: "#6b7280", "font-family": MONO,
        });
        t2.textContent = n.sub;
        g.appendChild(t2);
      }
      if (n.tag) {
        const t3 = el("text", {
          x: n._x + n._w - 8, y: n._y + 12, "text-anchor": "end",
          "font-size": "9", fill: "#b45309", "font-weight": "600",
        });
        t3.textContent = n.tag;
        g.appendChild(t3);
      }

      g.addEventListener("mousemove", ev => showTip(ev, n));
      g.addEventListener("mouseleave", hideTip);
      svg.appendChild(g);
    });

    root.appendChild(svg);
    return svg;
  };
})();
