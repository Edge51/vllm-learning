/* DeepSeek-V4.1-Flash 算子数据流图渲染器
 * 形状约定（经典深度学习数据流图）：
 *   gemm    = 梯形 + 底部缺口（矩阵乘 / GEMM）
 *   norm    = 圆角矩形（RMSNorm）
 *   rope    = 六边形（RoPE / 位置编码）
 *   quant   = 平行四边形（量化 / cast）
 *   softmax = 圆形（softmax）
 *   topk    = 菱形（topk / argmax / 路由）
 *   add     = 圆形 + 加号（残差 / 加权合并）
 *   cache   = 圆柱（KV cache 读写）
 *   comm    = 双线矩形（集合通信 / dispatch / combine）
 *   attn    = 圆角大矩形（注意力 kernel）
 *   act     = 三角形（silu / swiglu 激活）
 *   io      = 圆角矩形（输入输出）
 *   ops     = 圆角矩形（其他点算子）
 */
(function () {
  const W = 200, H = 48, DGAP = 118, COLGAP = 300, X0 = 140, Y0 = 70;
  let uid = 0;

  const SVGNS = "http://www.w3.org/2000/svg";

  function el(tag, attrs) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  // ---------- 节点几何 ----------
  function geom(shape, x, y, w, h) {
    const cx = x + w / 2, cy = y + h / 2;
    switch (shape) {
      case "gemm": {
        // 梯形（上宽下窄）+ 底部中央 V 形缺口（缺口朝下张开）
        const inset = 26, gw = 22, gh = 12;
        return `M ${x} ${y} L ${x + w} ${y} L ${x + w - inset} ${y + h} L ${cx + gw} ${y + h} L ${cx} ${y + h - gh} L ${cx - gw} ${y + h} L ${x + inset} ${y + h} Z`;
      }
      case "norm":
      case "ops":
      case "io":
      case "attn": {
        const r = 10;
        return `M ${x + r} ${y} L ${x + w - r} ${y} Q ${x + w} ${y} ${x + w} ${y + r} L ${x + w} ${y + h - r} Q ${x + w} ${y + h} ${x + w - r} ${y + h} L ${x + r} ${y + h} Q ${x} ${y + h} ${x} ${y + h - r} L ${x} ${y + r} Q ${x} ${y} ${x + r} ${y} Z`;
      }
      case "rope": {
        const n = 14;
        return `M ${x + n} ${y} L ${x + w - n} ${y} L ${x + w} ${cy} L ${x + w - n} ${y + h} L ${x + n} ${y + h} L ${x} ${cy} Z`;
      }
      case "quant": {
        const s = 16;
        return `M ${x + s} ${y} L ${x + w} ${y} L ${x + w - s} ${y + h} L ${x} ${y + h} Z`;
      }
      case "softmax":
      case "add": {
        const r = Math.min(w, h) / 2;
        const cx2 = x + r, cy2 = cy;
        return `M ${cx2} ${y} A ${r} ${r} 0 1 0 ${cx2} ${y + 2 * r} A ${r} ${r} 0 1 0 ${cx2} ${y} Z`;
      }
      case "topk": {
        return `M ${cx} ${y} L ${x + w} ${cy} L ${cx} ${y + h} L ${x} ${cy} Z`;
      }
      case "cache": {
        const ry = 9;
        return `M ${x} ${y + ry} A ${w / 2} ${ry} 0 0 1 ${x + w} ${y + ry} L ${x + w} ${y + h - ry} A ${w / 2} ${ry} 0 0 1 ${x} ${y + h - ry} Z`;
      }
      case "comm": {
        const r = 4, i = 4;
        return `M ${x + r} ${y} L ${x + w - r} ${y} Q ${x + w} ${y} ${x + w} ${y + r} L ${x + w} ${y + h - r} Q ${x + w} ${y + h} ${x + w - r} ${y + h} L ${x + r} ${y + h} Q ${x} ${y + h} ${x} ${y + h - r} L ${x} ${y + r} Q ${x} ${y} ${x + r} ${y} Z M ${x + i} ${y + i} L ${x + w - i} ${y + i} L ${x + w - i} ${y + h - i} L ${x + i} ${y + h - i} Z`;
      }
      case "act": {
        return `M ${cx} ${y} L ${x + w} ${y + h} L ${x} ${y + h} Z`;
      }
      default:
        return `M ${x} ${y} L ${x + w} ${y} L ${x + w} ${y + h} L ${x} ${y + h} Z`;
    }
  }

  function shapeColor(shape) {
    return {
      gemm: "#1f6feb", norm: "#238636", rope: "#8957e5", quant: "#9e6a03",
      softmax: "#bf4b8a", topk: "#a40e26", add: "#0d5c63", cache: "#6e40c9",
      comm: "#9a6700", attn: "#1a7f37", act: "#8250df", io: "#21262d", ops: "#30363d",
    }[shape] || "#30363d";
  }

  // ---------- 渲染 ----------
  window.renderGraph = function (root, spec) {
    const nodes = spec.nodes;
    const byId = {};
    nodes.forEach(n => { byId[n.id] = n; });

    // layout
    nodes.forEach(n => {
      n._w = n.w || W;
      n._h = n.h || (n.shape === "add" || n.shape === "softmax" ? 44 : H);
      n._x = X0 + (n.col || 0) * COLGAP + (n.dx || 0);
      n._y = Y0 + (n.layer || 0) * DGAP + (n.dy || 0);
    });

    const maxLayer = Math.max(...nodes.map(n => n.layer || 0));
    const cols = Math.max(...nodes.map(n => (n.col || 0) + 1)) + 1;
    const svgW = X0 * 2 + cols * COLGAP + W;
    const svgH = Y0 * 2 + maxLayer * DGAP + H + 40;

    const svg = el("svg", { width: svgW, height: svgH, viewBox: `0 0 ${svgW} ${svgH}` });
    svg.style.background = "#0d1117";

    // defs: arrow markers
    const defs = el("defs", {});
    [["#58a6ff", "arr"], ["#8b949e", "arr-dim"], ["#bc8cff", "arr-purple"], ["#3fb950", "arr-green"], ["#f85149", "arr-red"]].forEach(([c, id]) => {
      const m = el("marker", { id, viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" });
      m.appendChild(el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: c }));
      defs.appendChild(m);
    });
    svg.appendChild(defs);

    // edges first
    (spec.edges || []).forEach(e => {
      const a = byId[e.from], b = byId[e.to];
      if (!a || !b) return;
      const ax = a._x + a._w / 2, ay = a._y + a._h;
      const bx = b._x + b._w / 2, by = b._y;
      const my = (ay + by) / 2;
      const path = el("path", {
        d: `M ${ax} ${ay} C ${ax} ${my}, ${bx} ${my}, ${bx} ${by}`,
        fill: "none", stroke: e.color || "#58a6ff", "stroke-width": e.width || 1.6,
        "marker-end": `url(#${e.marker || "arr"})`, opacity: 0.85,
      });
      svg.appendChild(path);
      if (e.label) {
        const t = el("text", { x: (ax + bx) / 2, y: my + 4, fill: "#8b949e", "font-size": "10.5", "text-anchor": "middle", "font-family": "Consolas, monospace" });
        t.textContent = e.label;
        svg.appendChild(t);
      }
    });

    // nodes
    nodes.forEach(n => {
      const g = el("g", { class: "gnode", "data-id": n.id });
      const p = el("path", {
        d: geom(n.shape || "ops", n._x, n._y, n._w, n._h),
        fill: shapeColor(n.shape || "ops"),
        "fill-opacity": "0.22",
        stroke: shapeColor(n.shape || "ops"),
        "stroke-width": "1.5",
      });
      g.appendChild(p);

      // label
      const cx = n._x + n._w / 2;
      const label = el("text", { x: cx, y: n._y + n._h / 2 - 3, fill: "#e6edf3", "font-size": "12", "font-weight": "700", "text-anchor": "middle", "font-family": "-apple-system, PingFang SC, Microsoft YaHei, sans-serif" });
      label.textContent = n.label;
      g.appendChild(label);

      if (n.sub) {
        const s = el("text", { x: cx, y: n._y + n._h / 2 + 13, fill: "#8b949e", "font-size": "9.5", "text-anchor": "middle", "font-family": "Consolas, monospace" });
        s.textContent = n.sub;
        g.appendChild(s);
      }
      if (n.tag) {
        const t = el("text", { x: n._x + n._w - 6, y: n._y + 11, fill: n.tagColor || "#d29922", "font-size": "9", "text-anchor": "end" });
        t.textContent = n.tag;
        g.appendChild(t);
      }
      svg.appendChild(g);
    });

    // title
    if (spec.title) {
      const t = el("text", { x: X0, y: 34, fill: "#e6edf3", "font-size": "16", "font-weight": "700" });
      t.textContent = spec.title;
      svg.appendChild(t);
    }
    if (spec.subtitle) {
      const t = el("text", { x: X0, y: 52, fill: "#8b949e", "font-size": "12" });
      t.textContent = spec.subtitle;
      svg.appendChild(t);
    }

    root.appendChild(svg);
    return svg;
  };
})();
