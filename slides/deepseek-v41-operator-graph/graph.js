/* DeepSeek-V4.1-Flash 算子数据流图渲染器（日间 / 夜间双主题）
 *
 * 形状约定：
 *   gemm    = 上宽下窄的梯形，顶部中央 V 形缺口（矩阵乘）
 *   norm    = 圆角矩形（RMSNorm）
 *   rope    = 六边形（RoPE / 位置编码）
 *   quant   = 平行四边形（量化 / cast）
 *   softmax = 胶囊形（softmax / 归一）
 *   topk    = 菱形（topk / argmax / 路由；副标题放在图形下方）
 *   add     = 胶囊形（残差 / 加权合并）
 *   cache   = 圆柱（KV cache 读写）
 *   comm    = 双线圆角矩形（集合通信 / dispatch / combine）
 *   attn    = 粗边圆角矩形（注意力 kernel）
 *   act     = 尖朝下的三角形（silu / swiglu 门控激活；副标题放在图形下方）
 *   io      = 圆角矩形（输入输出）
 *   ops     = 圆角矩形（其他点算子）
 */
(function () {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";
  const MONO = "'SF Mono','JetBrains Mono',Consolas,'Liberation Mono',monospace";
  const SANS = "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif";

  const W = 200, H = 46, DGAP = 102, COLGAP = 286, X0 = 40;
  const THEME_KEY = "dsh-op-graph-theme";

  // ---------- 双主题调色板 ----------
  const THEMES = {
    light: {
      title: "#111827", subtitle: "#6b7280", colTitle: "#475569",
      colBg: "#f8fafc", colLine: "#e2e8f0",
      label: "#111827", sub: "#6b7280", tag: "#b45309",
      tagBg: "#fef3c7", tagStroke: "#f59e0b",
      edgeLabel: "#64748b", edgeLabelBg: "#ffffff", edgeLabelLine: "#e5e7eb",
      shapes: {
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
      },
      edges: {
        default: "#94a3b8", kv: "#8b5cf6", expert: "#10b981",
        shared: "#f59e0b", special: "#f59e0b",
      },
    },
    dark: {
      title: "#f1f5f9", subtitle: "#9aa4b2", colTitle: "#b8c2d4",
      colBg: "#141926", colLine: "#2a3142",
      label: "#e6e9f2", sub: "#9aa4b2", tag: "#fbbf24",
      tagBg: "#3a2f10", tagStroke: "#f59e0b",
      edgeLabel: "#9aa4b2", edgeLabelBg: "#1a1e27", edgeLabelLine: "#2a3040",
      shapes: {
        gemm:    { stroke: "#8b9bff", fill: "#1c2140" },
        attn:    { stroke: "#4db8e8", fill: "#0e2733" },
        norm:    { stroke: "#34d399", fill: "#0c2b22" },
        rope:    { stroke: "#a78bfa", fill: "#221a3d" },
        quant:   { stroke: "#eab308", fill: "#332a0a" },
        softmax: { stroke: "#f472b6", fill: "#33141f" },
        topk:    { stroke: "#fb7185", fill: "#351418" },
        add:     { stroke: "#4ade80", fill: "#0d2a17" },
        cache:   { stroke: "#c4b5fd", fill: "#241c3a" },
        comm:    { stroke: "#fb923c", fill: "#33200d" },
        act:     { stroke: "#2dd4bf", fill: "#0a2a25" },
        io:      { stroke: "#94a3b8", fill: "#1e2430" },
        ops:     { stroke: "#94a3b8", fill: "#232936" },
      },
      edges: {
        default: "#7d8aa0", kv: "#a78bfa", expert: "#34d399",
        shared: "#fbbf24", special: "#fbbf24",
      },
    },
  };

  const LEGACY = {
    "#bc8cff": "kv", "#6e40c9": "kv",
    "#3fb950": "expert", "#9a6700": "shared", "#d29922": "special",
  };

  // ---------- 主题管理 ----------
  function currentTheme() {
    const a = document.documentElement.getAttribute("data-theme");
    if (a === "dark" || a === "light") return a;
    try {
      const s = localStorage.getItem(THEME_KEY);
      if (s === "dark" || s === "light") return s;
    } catch (e) { /* ignore */ }
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function palette() { return THEMES[currentTheme()] || THEMES.light; }

  function ensureToggle() {
    if (document.getElementById("theme-toggle")) return;
    const b = document.createElement("button");
    b.id = "theme-toggle";
    b.setAttribute("aria-label", "切换日间/夜间主题");
    b.title = "切换日间 / 夜间";
    b.textContent = "🌙";
    document.body.appendChild(b);
    b.addEventListener("click", () => {
      const next = currentTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) { /* ignore */ }
      b.textContent = next === "dark" ? "☀" : "🌙";
      (window.__graphs || []).forEach(g => {
        g.root.innerHTML = "";
        renderGraph(g.root, g.spec);
      });
    });
    document.documentElement.setAttribute("data-theme", currentTheme());
    b.textContent = currentTheme() === "dark" ? "☀" : "🌙";
  }

  // ---------- 工具 ----------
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
        const gh = Math.min(10, h * 0.28);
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
        // 门控激活三角形：尖朝下（与主链自上而下的流向一致）
        return `M ${x} ${y} L ${x + w} ${y} L ${cx} ${y + h} Z`;
      case "softmax":
      case "add":
        return rounded(x, y, w, h, h / 2);   // 胶囊形
      default:
        return rounded(x, y, w, h, 10);
    }
  }

  // 图形在高度 yy（绝对坐标）处的内宽；用于保证文字不越出边框
  function innerWidthAt(shape, x, y, w, h, yy) {
    const cy = y + h / 2;
    const t = Math.max(0, Math.min(h, yy - y));
    switch (shape) {
      case "act": {               // 尖朝下三角形：顶部全宽 → 底部 0
        return Math.max(0, w * (1 - t / h));
      }
      case "topk": {              // 菱形：中心最宽 → 上下顶点为 0
        return Math.max(0, w * (1 - Math.abs(2 * t / h - 1)));
      }
      case "gemm": {              // 梯形：顶部全宽 → 底部收窄
        const inset = Math.min(24, w * 0.15);
        return Math.max(0, w - 2 * inset * (t / h));
      }
      case "rope": {              // 六边形：上/下斜边
        const n = Math.min(14, w * 0.09);
        const half = h / 2;
        const k = t < half ? t / half : (h - t) / half;
        return Math.max(0, w - 2 * n * (1 - k));
      }
      case "quant": {             // 平行四边形（斜边两侧同向平移）：宽度恒定 w-s
        const s = Math.min(14, w * 0.09);
        return Math.max(0, w - s);
      }
      case "cache": {             // 圆柱：上下椭圆弧收窄
        const ry = Math.min(8, h * 0.25);
        if (t < ry) return w * t / ry;
        if (h - t < ry) return w * (h - t) / ry;
        return w;
      }
      default:
        return w;
    }
  }

  // 估算文本宽度（无 canvas 依赖；仅用于标题/边标签等非约束场景）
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

  // 真实文本测量：用离屏 SVG text 的 getBBox，确保节点文字不越出图形边框
  let ms = null;
  function ensureMs() {
    if (!ms) {
      ms = document.createElementNS(SVGNS, "svg");
      ms.style.cssText = "position:absolute;width:0;height:0;overflow:hidden;";
      ms.setAttribute("aria-hidden", "true");
      document.body.appendChild(ms);
    }
    return ms;
  }
  function measureText(s, fs, family, weight) {
    const t = document.createElementNS(SVGNS, "text");
    t.setAttribute("font-size", fs);
    if (family) t.setAttribute("font-family", family);
    if (weight) t.setAttribute("font-weight", weight);
    t.textContent = s;
    const sv = ensureMs();
    sv.appendChild(t);
    const w = t.getBBox().width;
    sv.removeChild(t);
    return w;
  }
  function fitFont(s, base, maxW, min, family, weight) {
    let fs = base;
    while (fs > min && measureText(s, fs, family, weight) > maxW) fs -= 0.5;
    return fs;
  }

  let tipEl = null;
  function showTip(ev, n) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.style.cssText = "position:fixed;z-index:999;display:none;max-width:340px;padding:10px 12px;" +
        "border-radius:10px;background:var(--card);border:1px solid var(--line);box-shadow:0 12px 32px rgba(0,0,0,.22);" +
        "font-size:12px;color:var(--text);line-height:1.55;pointer-events:none;";
      document.body.appendChild(tipEl);
    }
    tipEl.innerHTML = "";
    const t1 = document.createElement("div");
    t1.style.cssText = "font-weight:700;font-size:13px;";
    t1.textContent = n.label;
    tipEl.appendChild(t1);
    if (n.sub) {
      const s = document.createElement("div");
      s.style.cssText = "color:var(--dim);font-family:" + MONO + ";font-size:11px;margin-top:3px;";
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
      s.style.cssText = "color:var(--dim);font-size:11px;margin-top:3px;";
      s.textContent = "源码：" + n.k;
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

  function isPointy(shape) { return shape === "act" || shape === "topk"; }

  // 长标签折两行：优先在 _ / 空格 / · 等可读位置切分，取两段长度最均衡者
  function splitTwoLines(label) {
    const n = label.length;
    if (n <= 1) return null;
    let best = null, bestScore = Infinity;
    for (let i = 1; i < n; i++) {
      const ch = label[i - 1];
      if (ch !== "_" && ch !== " " && ch !== "\u00b7" && ch !== "/" && ch !== "-") continue;
      const a = label.slice(0, i), b = label.slice(i).replace(/^[_ \u00b7/-]+/, "");
      if (!b) continue;
      const score = Math.max(a.length, b.length);
      if (score < bestScore) { bestScore = score; best = [a, b]; }
    }
    if (!best) {
      const mid = Math.floor(n / 2);
      return [label.slice(0, mid), label.slice(mid)];
    }
    return best;
  }

  window.renderGraph = function (root, spec) {
    const P = palette();
    const colTitles = spec.colTitles || null;
    const y0 = colTitles ? 108 : 86;

    const nodes = spec.nodes.map(n => Object.assign({}, n));
    nodes.forEach(n => {
      n._w = n.w || W;
      n._h = n.h || H;
      n._x = X0 + (n.col || 0) * COLGAP + (n.dx || 0);
      n._y = y0 + (n.layer || 0) * DGAP + (n.dy || 0);
      n._pointy = isPointy(n.shape);
      const cy0 = n._y + n._h / 2;
      const subBase0 = cy0 + 12.5 + 3;              // 副标题基线
      const innerS0 = Math.max(24,
        Math.min(
          innerWidthAt(n.shape, n._x, n._y, n._w, n._h, subBase0 - 8),
          innerWidthAt(n.shape, n._x, n._y, n._w, n._h, subBase0 + 2.5)
        ) - 12);
      n._subLong = !!n.sub && measureText(n.sub, 7, MONO) > innerS0;
      n._subBelow = (n._pointy || n._subLong) && !!n.sub;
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
    nodes.forEach(n => {
      const cxx = n._x + n._w / 2, cyy = n._y + n._h / 2;
      const b1 = (n.sub && !n._subBelow) ? (n.shape === "gemm" ? cyy - 1 : cyy - 4) : cyy + 4;
      const innerAt2 = (yy) => Math.max(24, innerWidthAt(n.shape, n._x, n._y, n._w, n._h, yy) - 12);
      const lim = Math.min(innerAt2(b1 - 11.25), innerAt2(b1 + 2.5));
      n._wrapped = measureText(n.label, 9, SANS, "600") > lim;
    });
    const extraH = nodes.some(n => n._subBelow || (n._wrapped && n.sub)) ? 18 : 0;
    const svgH = y0 + maxLayer * DGAP + H + 44 + extraH;

    const svg = el("svg", { width: svgW, height: svgH, viewBox: `0 0 ${svgW} ${svgH}` });
    svg.style.display = "block";
    svg.style.background = "transparent";

    // 悬停效果
    const styleEl = el("style", {});
    styleEl.textContent = ".gnode{cursor:default}.gnode path{transition:stroke-width .12s}.gnode:hover path{stroke-width:2.6}";
    svg.appendChild(styleEl);

    // arrow markers
    const defs = el("defs", {});
    Object.keys(P.edges).forEach(tone => {
      const m = el("marker", {
        id: "arr-" + tone, viewBox: "0 0 10 10", refX: "9", refY: "5",
        markerWidth: "6.5", markerHeight: "6.5", orient: "auto-start-reverse",
      });
      m.appendChild(el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: P.edges[tone] }));
      defs.appendChild(m);
    });
    svg.appendChild(defs);

    // 标题（居中）
    if (spec.title) {
      const t = el("text", { x: svgW / 2, y: 28, "text-anchor": "middle", "font-size": "16",
        "font-weight": "700", fill: P.title, "font-family": SANS });
      t.textContent = spec.title;
      svg.appendChild(t);
    }
    if (spec.subtitle) {
      const t = el("text", { x: svgW / 2, y: 49, "text-anchor": "middle", "font-size": "11.5",
        fill: P.subtitle, "font-family": SANS });
      t.textContent = spec.subtitle;
      svg.appendChild(t);
    }

    // 列标题 + 列背景
    if (colTitles) {
      colTitles.forEach((title, col) => {
        if (!title) return;
        const cx = colShift + X0 + col * COLGAP + W / 2;
        const t = el("text", { x: cx, y: 80, "text-anchor": "middle", "font-size": "11.5",
          "font-weight": "600", fill: P.colTitle, "font-family": SANS });
        t.textContent = title;
        svg.appendChild(t);
      });
      for (let col = 1; col <= maxCol; col++) {
        const ns = nodes.filter(n => (n.col || 0) === col);
        if (!ns.length) continue;
        const minY = Math.min(...ns.map(n => n._y)) - 16;
        const maxY = Math.max(...ns.map(n => n._y + n._h)) + 16;
        const minX = Math.min(...ns.map(n => n._x)) - 16;
        const maxX = Math.max(...ns.map(n => n._x + n._w)) + 16;
        const rect = el("rect", { x: minX, y: minY, width: maxX - minX, height: maxY - minY,
          rx: 14, fill: P.colBg, stroke: P.colLine, "stroke-width": 1, "stroke-dasharray": "4 4" });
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
        d, fill: "none", stroke: P.edges[tone] || P.edges.default,
        "stroke-width": 1.5, "stroke-opacity": 0.8,
        "marker-end": `url(#arr-${tone})`,
      }));
      if (e.label) {
        const fs = 10.5;
        const tw = textWidth(e.label, fs);
        svg.appendChild(el("rect", {
          x: lx - tw / 2 - 5, y: ly - 8, width: tw + 10, height: 16, rx: 8,
          fill: P.edgeLabelBg, stroke: P.edgeLabelLine, "stroke-width": 1, opacity: 0.96,
        }));
        const t = el("text", {
          x: lx, y: ly + 3.6, "text-anchor": "middle", "font-size": fs,
          fill: P.edgeLabel, "font-family": MONO,
        });
        t.textContent = e.label;
        svg.appendChild(t);
      }
    });

    // ---------- 节点 ----------
    nodes.forEach(n => {
      const col = P.shapes[n.shape] || P.shapes.ops;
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
      const hasSub = !!n.sub;
      const innerAt = (yy) => Math.max(24, innerWidthAt(n.shape, n._x, n._y, n._w, n._h, yy) - 12);

      // 标签布局：优先单行（字号 12.5→9）；放不下则折两行完整保留调用名
      const base1 = hasSub && !n._subBelow ? (n.shape === "gemm" ? cy - 1 : cy - 4) : cy + 4;
      const fit1 = () => Math.min(innerAt(base1 - 11.25), innerAt(base1 + 2.5));
      let fs1 = 12.5;
      while (fs1 > 9 && measureText(n.label, fs1, SANS, "600") > fit1()) fs1 -= 0.5;
      let labelLines = [n.label], labelYs = [base1], labelFs = [fs1], subBelow = n._subBelow;
      if (measureText(n.label, fs1, SANS, "600") > fit1()) {
        const parts = splitTwoLines(n.label);
        if (parts && parts[1]) {
          const ys = [cy - 7, cy + 7];
          const limit = Math.min(
            innerAt(ys[0] - 10), innerAt(ys[0] + 2.5),
            innerAt(ys[1] - 10), innerAt(ys[1] + 2.5)
          );
          let fs2 = 11.5;
          while (fs2 > 7 && Math.max(measureText(parts[0], fs2, SANS, "600"), measureText(parts[1], fs2, SANS, "600")) > limit) fs2 -= 0.5;
          if (fs2 >= 7) {
            labelLines = parts; labelYs = ys; labelFs = [fs2, fs2]; subBelow = true;
          } else {
            labelLines = [n.label]; labelYs = [cy + 4]; labelFs = [8]; subBelow = true;
          }
        } else {
          labelLines = [n.label]; labelYs = [cy + 4]; labelFs = [8]; subBelow = true;
        }
      }
      labelLines.forEach((ln, i) => {
        const t1 = el("text", {
          class: "glabel", x: cx, y: labelYs[i], "text-anchor": "middle",
          "font-size": labelFs[i], "font-weight": "600", fill: P.label,
          "font-family": SANS,
        });
        t1.textContent = ln;
        g.appendChild(t1);
      });

      if (hasSub) {
        if (subBelow) {
          // 尖形图形或标签折行后：副标题放在图形下方，避免压边框
          const fs2 = fitFont(n.sub, 9.5, n._w - 16, 8, MONO);
          const t2 = el("text", {
            class: "gsub-out", x: cx, y: n._y + n._h + 13, "text-anchor": "middle", "font-size": fs2,
            fill: P.sub, "font-family": MONO,
          });
          t2.textContent = n.sub;
          g.appendChild(t2);
        } else {
          const subY = cy + 12.5;
          const subBase = subY + 3;   // 副标题基线
          const innerS = Math.max(24,
            Math.min(
              innerWidthAt(n.shape, n._x, n._y, n._w, n._h, subBase - 8),
              innerWidthAt(n.shape, n._x, n._y, n._w, n._h, subBase + 2.5)
            ) - 12);
          let fs2 = fitFont(n.sub, 9.5, innerS, 7, MONO);
          if (measureText(n.sub, fs2, MONO) > innerS) {
            // 兜底：仍然放不下则转图形下方
            fs2 = fitFont(n.sub, 9.5, n._w - 16, 8, MONO);
            const t2 = el("text", {
              class: "gsub-out", x: cx, y: n._y + n._h + 13, "text-anchor": "middle", "font-size": fs2,
              fill: P.sub, "font-family": MONO,
            });
            t2.textContent = n.sub;
            g.appendChild(t2);
          } else {
            const t2 = el("text", {
              class: "gsub", x: cx, y: subBase, "text-anchor": "middle", "font-size": fs2,
              fill: P.sub, "font-family": MONO,
            });
            t2.textContent = n.sub;
            g.appendChild(t2);
          }
        }
      }

      // 标签：画在节点右上角外侧的小胶囊，不与图形边框重叠
      if (n.tag) {
        const fs3 = 9;
        const tw = textWidth(n.tag, fs3);
        const pw = tw + 12, ph = 14;
        const px = n._x + n._w - pw - 2, py = n._y - ph - 5;
        const pill = el("rect", {
          x: px, y: py, width: pw, height: ph, rx: 7,
          fill: P.tagBg, stroke: P.tagStroke, "stroke-width": 1,
        });
        g.appendChild(pill);
        const t3 = el("text", {
          class: "gtag", x: px + pw / 2, y: py + ph - 4.5, "text-anchor": "middle",
          "font-size": fs3, fill: P.tag, "font-weight": "600",
        });
        t3.textContent = n.tag;
        g.appendChild(t3);
      }

      g.addEventListener("mousemove", ev => showTip(ev, n));
      g.addEventListener("mouseleave", hideTip);
      svg.appendChild(g);
    });

    root.appendChild(svg);
    if (!window.__graphs) window.__graphs = [];
    window.__graphs.push({ root, spec });
    return svg;
  };

  // 页面加载完成后确保主题按钮存在
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", ensureToggle);
  } else {
    ensureToggle();
  }
})();
