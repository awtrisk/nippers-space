(() => {
  "use strict";

  const PALETTE = {
    human: "#2b6cb0",
    humanPost: "#1e4e8c",
    humanPre: "#4c8bd1",
    ai: "#d94f3d",
    assisted: "#d4901a",
    humanized: "#6d4aff",
    extHumanized: "#9d2c6a",
    muted: "#7b8698",
    forest: "#162238",
    blue: "#0d9488",
    red: "#dc2626",
  };

  const FAMILY_COLORS = {
    human: "#7b8794",
    anthropic: "#e11d48",
    openai: "#10b981",
    google: "#2563eb",
    qwen: "#f59e0b",
    deepseek: "#9a3412",
    minimax: "#7c3aed",
    zhipu: "#ec4899",
    mistral: "#06b6d4",
    external_humanizer: "#a21caf",
  };

  const FAMILY_NAMES = {
    human: "Human",
    anthropic: "Anthropic (Opus/Sonnet)",
    openai: "OpenAI (GPT-6 / 5.6)",
    google: "Google (Gemma-4)",
    qwen: "Qwen (3.6 / 4-Max)",
    deepseek: "DeepSeek (v4)",
    minimax: "MiniMax (M3)",
    zhipu: "Zhipu (GLM-5.3)",
    mistral: "Mistral (Small-4)",
    external_humanizer: "External Humanizer",
  };

  const DOMAIN_NAMES = {
    abstracts: "Scientific Abstracts",
    plos_prose: "PLOS Biology/Prose",
    essays_2026: "2026 Essays",
    imdb_reviews: "IMDb Reviews",
    yelp_reviews: "Yelp Reviews",
    reddit_fiction: "Reddit Fiction",
    wiki_paraphrased: "Wiki Paraphrased",
    general_humanized: "General Humanized",
  };

  const SVG_NS = "http://www.w3.org/2000/svg";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let DATA = null;
  let heroColorMode = "binary";
  let heroFilter = null;
  let heroHoverIdx = null;
  let heroLayerPos = 11.0;
  let heroPlaying = !reducedMotion;
  let heroAnimDir = -1;
  let heroLastTs = 0;
  let heroScreenPts = [];

  let stripProjMode = "pca";
  let stripColorMode = "simplex";

  let horseshoeLayer = 39;
  let horseshoeProj = "pca";
  let horseshoeFilter = null;
  let horseshoeHoverIdx = null;
  let horseshoeView = { zoom: 1, panX: 0, panY: 0 };
  let horseshoeScreenPts = [];

  let familyLayer = 39;
  let familyProj = "tsne";
  let familyFilter = null;
  let familyHoverIdx = null;
  let familyView = { zoom: 1, panX: 0, panY: 0 };
  let familyScreenPts = [];

  let fig2Mode = "all";
  let fig6Tab = "lora";
  let steerIdx = 0;

  let modalOpen = false;
  let modalProjMode = "pca";
  let modalColorMode = "binary";
  let modalFilter = null;
  let modalHoverIdx = null;
  let modalView = { zoom: 1, panX: 0, panY: 0 };
  let modalLayerPos = 11.0;
  let modalPlaying = false;
  let modalAnimDir = -1;
  let modalScreenPts = [];

  function svgEl(tag, attrs = {}, textContent = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (textContent !== null) {
      el.textContent = textContent;
    }
    return el;
  }

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function pointVisible(pt, mode) {
    if (mode === "binary") {
      return pt.g === "human_post" || pt.g === "human_pre" || pt.g === "ai_generated";
    }
    if (mode === "family") {
      return pt.g === "human_post" || pt.g === "human_pre" || pt.g === "ai_generated";
    }
    return true;
  }

  function pointFilterKey(pt, mode) {
    if (mode === "binary") {
      return pt.g === "human_post" || pt.g === "human_pre" ? "human" : "ai";
    }
    if (mode === "simplex") {
      if (pt.g === "human_post" || pt.g === "human_pre") return "human";
      return pt.g;
    }
    return pt.f;
  }

  function pointColor(pt, mode) {
    if (mode === "binary") {
      return pt.g === "human_post" || pt.g === "human_pre" ? PALETTE.human : PALETTE.ai;
    }
    if (mode === "simplex") {
      if (pt.g === "human_post" || pt.g === "human_pre") return PALETTE.human;
      if (pt.g === "ai_generated") return PALETTE.ai;
      if (pt.g === "ai_assisted") return PALETTE.assisted;
      if (pt.g === "humanized_anthropic") return PALETTE.humanized;
      return PALETTE.extHumanized;
    }
    return FAMILY_COLORS[pt.f] || PALETTE.muted;
  }

  function renderLegend(container, mode, activeFilter = null, onToggle = null) {
    clearEl(container);
    let entries;
    if (mode === "binary") {
      entries = [
        ["human", "Human", PALETTE.human],
        ["ai", "Direct AI (8 families)", PALETTE.ai],
      ];
    } else if (mode === "simplex") {
      entries = [
        ["human", "Human", PALETTE.human],
        ["ai_generated", "Direct AI", PALETTE.ai],
        ["ai_assisted", "AI-Assisted", PALETTE.assisted],
        ["humanized_anthropic", "Humanized (Anthropic)", PALETTE.humanized],
        ["external_humanizer", "External Humanizers", PALETTE.extHumanized],
      ];
    } else {
      entries = Object.entries(FAMILY_COLORS)
        .filter(([k]) => k !== "external_humanizer")
        .map(([k, col]) => [k, FAMILY_NAMES[k] || k, col]);
    }
    for (const [key, label, col] of entries) {
      const dot = document.createElement("span");
      dot.className = "legend-dot";
      dot.style.backgroundColor = col;
      const txt = document.createElement("span");
      txt.textContent = label;

      if (onToggle) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "legend-chip";
        if (activeFilter === key) chip.classList.add("active");
        else if (activeFilter && activeFilter !== key) chip.classList.add("dimmed");
        chip.setAttribute("aria-pressed", String(activeFilter === key));
        chip.append(dot, txt);
        chip.addEventListener("click", () => onToggle(activeFilter === key ? null : key));
        container.appendChild(chip);
      } else {
        const item = document.createElement("span");
        item.className = "legend-item";
        item.append(dot, txt);
        container.appendChild(item);
      }
    }
  }

  function interpolateLayerCoords(pos, projMode) {
    const layers = projMode === "tsne" ? DATA.meta.strip_layers : DATA.meta.pca_layers;
    const coordMap = projMode === "tsne" ? DATA.embedding.tsne : DATA.embedding.pca;
    const clamped = Math.max(0, Math.min(layers.length - 1, pos));
    const i0 = Math.floor(clamped);
    const i1 = Math.min(layers.length - 1, i0 + 1);
    const t = clamped - i0;
    const c0 = coordMap[String(layers[i0])];
    const c1 = coordMap[String(layers[i1])];
    const displayLayer = Math.round(layers[i0] * (1 - t) + layers[i1] * t);
    const out = new Array(c0.length);
    for (let i = 0; i < c0.length; i++) {
      out[i] = [c0[i][0] * (1 - t) + c1[i][0] * t, c0[i][1] * (1 - t) + c1[i][1] * t];
    }
    return { coords: out, displayLayer };
  }

  function drawScatterCanvas(canvas, coords, colorMode, opts = {}) {
    const cfg = typeof opts === "number" ? { radius: opts, pad: arguments[4] ?? 26 } : opts;
    const radius = cfg.radius ?? 3.6;
    const pad = cfg.pad ?? 26;
    const fitMode = cfg.fitMode ?? "uniform";
    const filterKey = cfg.filterKey ?? null;
    const hoverIdx = cfg.hoverIdx ?? null;
    const zoom = cfg.zoom ?? 1;
    const panX = cfg.panX ?? 0;
    const panY = cfg.panY ?? 0;

    canvas.classList.toggle("pannable", zoom > 1.01);

    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(120, Math.round(rect.width));
    const h = Math.max(120, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pts = DATA.embedding.points;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const visibleIndices = [];
    for (let i = 0; i < pts.length; i++) {
      if (!pointVisible(pts[i], colorMode)) continue;
      visibleIndices.push(i);
      const [nx, ny] = coords[i];
      if (nx < minX) minX = nx;
      if (nx > maxX) maxX = nx;
      if (ny < minY) minY = ny;
      if (ny > maxY) maxY = ny;
    }
    if (visibleIndices.length === 0) {
      minX = -1; maxX = 1; minY = -1; maxY = 1;
    }
    const dx = Math.max(maxX - minX, 1e-4);
    const dy = Math.max(maxY - minY, 1e-4);
    const spanX = Math.max(20, w - 2 * pad);
    const spanY = Math.max(20, h - 2 * pad);
    const uniformScale = Math.min(spanX / dx, spanY / dy);
    const midX = (minX + maxX) * 0.5;
    const midY = (minY + maxY) * 0.5;

    const toScreen = (nx, ny) => {
      let baseSx, baseSy;
      if (fitMode === "fill") {
        baseSx = pad + ((nx - minX) / dx) * spanX;
        baseSy = pad + (1 - (ny - minY) / dy) * spanY;
      } else {
        baseSx = w * 0.5 + (nx - midX) * uniformScale;
        baseSy = h * 0.5 - (ny - midY) * uniformScale;
      }
      return [
        w * 0.5 + (baseSx - w * 0.5) * zoom + panX,
        h * 0.5 + (baseSy - h * 0.5) * zoom + panY,
      ];
    };

    const drawOrder = [];
    for (const i of visibleIndices) {
      const matched = !filterKey || pointFilterKey(pts[i], colorMode) === filterKey;
      const special = pts[i].g === "ai_assisted" || pts[i].g.includes("humanized") || pts[i].g === "external_humanizer" ? 1 : 0;
      const tier = matched ? 2 + special : 0;
      drawOrder.push([tier, i, matched]);
    }
    drawOrder.sort((a, b) => a[0] - b[0]);

    const screen = [];
    let hoverDrawn = null;
    for (const [, i, matched] of drawOrder) {
      const pt = pts[i];
      const [nx, ny] = coords[i];
      const [sx, sy] = toScreen(nx, ny);
      const col = pointColor(pt, colorMode);
      const r = filterKey ? (matched ? radius + 0.9 : Math.max(2.1, radius - 0.8)) : radius;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.globalAlpha = filterKey ? (matched ? 0.92 : 0.1) : 0.85;
      ctx.fill();
      screen.push({ idx: i, sx, sy, matched });
      if (hoverIdx === i) {
        hoverDrawn = { sx, sy, col, r };
      }
    }

    if (hoverDrawn) {
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(hoverDrawn.sx, hoverDrawn.sy, hoverDrawn.r + 3.4, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(hoverDrawn.sx, hoverDrawn.sy, hoverDrawn.r + 1.5, 0, Math.PI * 2);
      ctx.fillStyle = hoverDrawn.col;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(hoverDrawn.sx, hoverDrawn.sy, hoverDrawn.r + 3.4, 0, Math.PI * 2);
      ctx.strokeStyle = "#151c28";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    ctx.globalAlpha = 1;
    return screen;
  }

  function formatPointHeading(pt) {
    const fam = FAMILY_NAMES[pt.f] || pt.f;
    if (pt.g === "human_post") return "Human (2026 Formal)";
    if (pt.g === "human_pre") return "Human (Pre-2026 Informal)";
    if (pt.g === "ai_assisted") return `AI-Assisted (${fam} · ${pt.m})`;
    if (pt.g === "humanized_anthropic") return `Humanized (${fam} · ${pt.m})`;
    if (pt.g === "external_humanizer") return `External Humanizer (${pt.m})`;
    return pt.m ? `${fam} · ${pt.m}` : fam;
  }

  // Hover tooltip over any interactive scatter canvas
  const tooltipEl = document.getElementById("scatterTooltip");
  function attachScatterTooltip(canvas, getScreenPts, getColorMode, onHoverChange) {
    let curHover = null;
    canvas.addEventListener("mousemove", (ev) => {
      if (canvas.classList.contains("dragging")) {
        tooltipEl.classList.remove("visible");
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const screen = getScreenPts();
      let bestMatched = null;
      let bestMatchedD2 = 196; // 14px radius
      let bestDimmed = null;
      let bestDimmedD2 = 196;

      for (const item of screen) {
        const dx = item.sx - mx;
        const dy = item.sy - my;
        const d2 = dx * dx + dy * dy;
        if (item.matched !== false) {
          if (d2 < bestMatchedD2) {
            bestMatchedD2 = d2;
            bestMatched = item;
          }
        } else if (d2 < bestDimmedD2) {
          bestDimmedD2 = d2;
          bestDimmed = item;
        }
      }

      const best = bestMatched || bestDimmed;
      const nextHover = best ? best.idx : null;
      if (nextHover !== curHover) {
        curHover = nextHover;
        if (onHoverChange) onHoverChange(nextHover);
      }

      if (!best) {
        tooltipEl.classList.remove("visible");
        return;
      }
      const pt = DATA.embedding.points[best.idx];
      clearEl(tooltipEl);

      const metaRow = document.createElement("div");
      metaRow.className = "tooltip-meta-row";
      const dot = document.createElement("span");
      dot.className = "tooltip-dot";
      dot.style.backgroundColor = pointColor(pt, getColorMode());
      const meta = document.createElement("div");
      meta.className = "tooltip-meta";
      meta.textContent = formatPointHeading(pt);
      metaRow.append(dot, meta);

      const domRow = document.createElement("div");
      domRow.textContent = `Domain: ${DOMAIN_NAMES[pt.d] || pt.d}`;

      const stats = document.createElement("div");
      stats.textContent = `R2 [H: ${pt.p[0].toFixed(2)}, A: ${pt.p[1].toFixed(2)}, G: ${pt.p[2].toFixed(2)}] | Base PPL: ${pt.ppl}`;

      const snip = document.createElement("div");
      snip.className = "tooltip-snippet";
      snip.textContent = pt.s;

      tooltipEl.append(metaRow, domRow, stats, snip);
      const left = Math.min(window.innerWidth - 325, ev.clientX + 14);
      const top = Math.min(window.innerHeight - 165, ev.clientY + 14);
      tooltipEl.style.left = `${Math.max(10, left)}px`;
      tooltipEl.style.top = `${Math.max(10, top)}px`;
      tooltipEl.classList.add("visible");
    });

    canvas.addEventListener("mouseleave", () => {
      tooltipEl.classList.remove("visible");
      if (curHover !== null) {
        curHover = null;
        if (onHoverChange) onHoverChange(null);
      }
    });
  }

  function attachCanvasPan(canvas, viewState, onRedraw) {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origX = 0;
    let origY = 0;

    canvas.addEventListener("mousedown", (ev) => {
      if (viewState.zoom <= 1.01) return;
      dragging = true;
      startX = ev.clientX;
      startY = ev.clientY;
      origX = viewState.panX;
      origY = viewState.panY;
      canvas.classList.add("dragging");
      tooltipEl.classList.remove("visible");
    });

    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      viewState.panX = origX + (ev.clientX - startX);
      viewState.panY = origY + (ev.clientY - startY);
      onRedraw();
    });

    window.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      canvas.classList.remove("dragging");
    });

    canvas.addEventListener("dblclick", () => {
      if (viewState.zoom === 1 && viewState.panX === 0 && viewState.panY === 0) return;
      viewState.zoom = 1;
      viewState.panX = 0;
      viewState.panY = 0;
      onRedraw();
    });
  }

  function stepZoom(viewState, factor) {
    const next = Math.max(1, Math.min(6, Number((viewState.zoom * factor).toFixed(3))));
    viewState.zoom = next;
    if (next <= 1.01) {
      viewState.zoom = 1;
      viewState.panX = 0;
      viewState.panY = 0;
    }
  }

  function renderHeroLegend() {
    renderLegend(document.getElementById("heroLegend"), heroColorMode, heroFilter, (next) => {
      heroFilter = next;
      renderHeroLegend();
      renderHeroFrame();
    });
  }

  function renderHeroFrame() {
    const canvas = document.getElementById("heroCanvas");
    const { coords, displayLayer } = interpolateLayerCoords(heroLayerPos, "pca");
    document.getElementById("heroLayerLabel").textContent = `Layer ${displayLayer}`;
    document.getElementById("heroLayerSlider").value = String(heroLayerPos.toFixed(2));
    heroScreenPts = drawScatterCanvas(canvas, coords, heroColorMode, {
      radius: 3.8,
      pad: 28,
      fitMode: "uniform",
      filterKey: heroFilter,
      hoverIdx: heroHoverIdx,
    });
  }

  function renderModalLegend() {
    renderLegend(document.getElementById("modalLegend"), modalColorMode, modalFilter, (next) => {
      modalFilter = next;
      renderModalLegend();
      renderModalFrame();
    });
  }

  function renderModalFrame() {
    if (!modalOpen) return;
    const canvas = document.getElementById("modalCanvas");
    const { coords, displayLayer } = interpolateLayerCoords(modalLayerPos, modalProjMode);
    document.getElementById("modalLayerLabel").textContent = `Layer ${displayLayer}`;
    document.getElementById("modalLayerSlider").value = String(modalLayerPos.toFixed(2));
    modalScreenPts = drawScatterCanvas(canvas, coords, modalColorMode, {
      radius: 4.3,
      pad: 34,
      fitMode: modalProjMode === "tsne" ? "fill" : "uniform",
      filterKey: modalFilter,
      hoverIdx: modalHoverIdx,
      zoom: modalView.zoom,
      panX: modalView.panX,
      panY: modalView.panY,
    });
  }

  function renderStrip() {
    const grid = document.getElementById("stripGrid");
    clearEl(grid);
    const layers = DATA.meta.strip_layers;
    const coordMap = stripProjMode === "tsne" ? DATA.embedding.tsne : DATA.embedding.pca;
    for (const li of layers) {
      const cell = document.createElement("div");
      cell.className = "strip-cell";
      const title = document.createElement("h3");
      title.className = "strip-cell-title";
      title.textContent = `Layer ${li}`;
      const canvas = document.createElement("canvas");
      canvas.className = "strip-canvas";
      cell.append(title, canvas);
      grid.appendChild(cell);
      requestAnimationFrame(() => {
        drawScatterCanvas(canvas, coordMap[String(li)], stripColorMode, {
          radius: 2.5,
          pad: 14,
          fitMode: stripProjMode === "tsne" ? "fill" : "uniform",
        });
      });
    }
  }

  // Generic crisp SVG line chart
  function renderLineChart(svgElRef, legendElRef, seriesList, options = {}) {
    clearEl(svgElRef);
    clearEl(legendElRef);
    const W = options.width || 880;
    const H = options.height || 310;
    const pad = options.pad || { l: 54, r: 24, t: 22, b: 42 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const xMin = options.xMin ?? 0;
    const xMax = options.xMax ?? 39;
    const yMin = options.yMin ?? 0.4;
    const yMax = options.yMax ?? 1.02;

    const xPx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * cw;
    const yPx = (y) => pad.t + ch - ((y - yMin) / (yMax - yMin)) * ch;

    // Grid + Y ticks
    const yTicks = options.yTicks || [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    for (const yt of yTicks) {
      const yp = yPx(yt);
      svgElRef.appendChild(svgEl("line", { x1: pad.l, y1: yp, x2: W - pad.r, y2: yp, class: "chart-grid-line" }));
      svgElRef.appendChild(
        svgEl("text", { x: pad.l - 10, y: yp + 4, "text-anchor": "end", class: "chart-axis-text" }, `${Math.round(yt * 100)}%`)
      );
    }

    // X ticks
    const xTicks = options.xTicks || [0, 6, 12, 18, 20, 26, 32, 39];
    for (const xt of xTicks) {
      const xp = xPx(xt);
      svgElRef.appendChild(svgEl("line", { x1: xp, y1: pad.t, x2: xp, y2: pad.t + ch, stroke: "#edf0f5", "stroke-width": 1 }));
      svgElRef.appendChild(
        svgEl("text", { x: xp, y: H - 14, "text-anchor": "middle", class: "chart-axis-text" }, `L${xt}`)
      );
    }

    if (options.splitLine !== undefined) {
      const sx = xPx(options.splitLine);
      svgElRef.appendChild(
        svgEl("line", { x1: sx, y1: pad.t, x2: sx, y2: pad.t + ch, stroke: "#151c28", "stroke-width": 1.3, "stroke-dasharray": "4 4" })
      );
      svgElRef.appendChild(
        svgEl("text", { x: sx + 6, y: pad.t + 14, class: "chart-axis-text", fill: "#151c28" }, options.splitLabel || "L20 Split")
      );
    }

    if (options.chanceLine !== undefined) {
      const cy = yPx(options.chanceLine);
      svgElRef.appendChild(
        svgEl("line", { x1: pad.l, y1: cy, x2: W - pad.r, y2: cy, stroke: "#98a3b5", "stroke-dasharray": "3 4", "stroke-width": 1.2 })
      );
    }

    for (const ser of seriesList) {
      const ptsStr = ser.layers.map((l, i) => `${xPx(l).toFixed(1)},${yPx(ser.values[i]).toFixed(1)}`).join(" ");
      svgElRef.appendChild(
        svgEl("polyline", {
          fill: "none",
          stroke: ser.color,
          "stroke-width": ser.width || 2.4,
          "stroke-dasharray": ser.dash || "none",
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
          points: ptsStr,
        })
      );
      // Key end / peak markers
      const lastI = ser.values.length - 1;
      svgElRef.appendChild(
        svgEl("circle", { cx: xPx(ser.layers[lastI]), cy: yPx(ser.values[lastI]), r: 3.8, fill: ser.color })
      );
      if (ser.peakLayer !== undefined) {
        const pi = ser.layers.indexOf(ser.peakLayer);
        if (pi >= 0) {
          svgElRef.appendChild(
            svgEl("circle", { cx: xPx(ser.layers[pi]), cy: yPx(ser.values[pi]), r: 4.5, fill: "#ffffff", stroke: ser.color, "stroke-width": 2 })
          );
        }
      }

      const item = document.createElement("span");
      item.className = "legend-item";
      const dot = document.createElement("span");
      dot.className = "legend-dot";
      dot.style.backgroundColor = ser.color;
      const txt = document.createElement("span");
      txt.textContent = ser.label;
      item.append(dot, txt);
      legendElRef.appendChild(item);
    }
  }

  function renderFig2() {
    const p = DATA.probes_h_vs_ai;
    const ref = DATA.pangram_ref;
    const allSeries = [
      { label: "Pangram 3.3.2 (Fig. 2 published, 100% by L24)", color: "#1f2937", layers: ref.layers_even, values: ref.fig2_h_vs_ai, dash: "2 4", width: 2.2 },
      { label: "Nippers Repeat2 (peak 98.8% at L18)", color: PALETTE.ai, layers: p.r2_raw.layers, values: p.r2_raw.values, peakLayer: 18, width: 2.8 },
      { label: "Base Qwen3.6 (peak 95.4% at L19)", color: PALETTE.muted, layers: p.base_qwen36.layers, values: p.base_qwen36.values, peakLayer: 19, dash: "5 4" },
      { label: "Base-PPL Residualized (peak 94.0% at L20)", color: PALETTE.forest, layers: p.r2_ppl_resid.layers, values: p.r2_ppl_resid.values, peakLayer: 20 },
      { label: "Formatting Residualized (peak 90.8% at L38)", color: PALETTE.blue, layers: p.r2_fmt_resid.layers, values: p.r2_fmt_resid.values, peakLayer: 38 },
    ];
    const shown = fig2Mode === "all" ? allSeries : allSeries.slice(0, 3);
    renderLineChart(document.getElementById("fig2Svg"), document.getElementById("fig2Legend"), shown, {
      xMax: 40,
      yMin: 0.72,
      yMax: 1.02,
      yTicks: [0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
      xTicks: [0, 6, 12, 20, 26, 32, 40],
      splitLine: 19.5,
      splitLabel: "Nippers 64x Compression (L19->L20)",
    });
  }

  function renderHorseshoeLegend() {
    const leg = document.getElementById("nippersL39HorseshoeLegend");
    if (!leg) return;
    renderLegend(leg, "simplex", horseshoeFilter, (next) => {
      horseshoeFilter = next;
      renderHorseshoeLegend();
      renderHorseshoeCompare();
    });
  }

  function renderHorseshoeCompare() {
    const canvas = document.getElementById("nippersL39HorseshoeCanvas");
    const leg = document.getElementById("nippersL39HorseshoeLegend");
    const titleEl = document.getElementById("horseshoeTitle");
    if (!canvas || !leg) return;
    if (titleEl) {
      titleEl.textContent = `Ours: Nippers Layer ${horseshoeLayer} ${horseshoeProj === "tsne" ? "t-SNE" : "PCA"} (4-Way Simplex, N = 540)`;
    }
    const coords = horseshoeProj === "tsne" ? DATA.embedding.tsne[String(horseshoeLayer)] : DATA.embedding.pca[String(horseshoeLayer)];
    horseshoeScreenPts = drawScatterCanvas(canvas, coords, "simplex", {
      radius: 3.9,
      pad: 26,
      fitMode: horseshoeProj === "tsne" ? "fill" : "uniform",
      filterKey: horseshoeFilter,
      hoverIdx: horseshoeHoverIdx,
      zoom: horseshoeView.zoom,
      panX: horseshoeView.panX,
      panY: horseshoeView.panY,
    });
  }

  function renderFamilyLegend() {
    const leg = document.getElementById("nippersL39FamilyLegend");
    if (!leg) return;
    renderLegend(leg, "family", familyFilter, (next) => {
      familyFilter = next;
      renderFamilyLegend();
      renderFamilyCompare();
    });
  }

  function renderFamilyCompare() {
    const canvas = document.getElementById("nippersL39FamilyCanvas");
    const leg = document.getElementById("nippersL39FamilyLegend");
    const titleEl = document.getElementById("familyTitle");
    if (!canvas || !leg) return;
    if (titleEl) {
      titleEl.textContent = `Ours: Nippers Layer ${familyLayer} Model-Family ${familyProj === "tsne" ? "t-SNE" : "PCA"} (8 AI Families + Human)`;
    }
    const coords = familyProj === "tsne" ? DATA.embedding.tsne[String(familyLayer)] : DATA.embedding.pca[String(familyLayer)];
    familyScreenPts = drawScatterCanvas(canvas, coords, "family", {
      radius: 4.1,
      pad: 28,
      fitMode: familyProj === "tsne" ? "fill" : "uniform",
      filterKey: familyFilter,
      hoverIdx: familyHoverIdx,
      zoom: familyView.zoom,
      panX: familyView.panX,
      panY: familyView.panY,
    });
  }

  function renderFig4() {
    const f = DATA.probes_family_7way;
    const ref = DATA.pangram_ref;
    renderLineChart(
      document.getElementById("fig4aSvg"),
      document.getElementById("fig4aLegend"),
      [
        { label: "Pangram 3.3.2 (6-family, peaks 91% -> 87%)", color: "#1f2937", layers: ref.layers_even, values: ref.fig5_family_332, dash: "2 4", peakLayer: 32, width: 2.2 },
        { label: "Pangram 3.2 (6-family, decays 79% -> 72%)", color: "#7c3aed", layers: ref.layers_even, values: ref.fig7_family_32, dash: "6 4", peakLayer: 20, width: 2.0 },
        { label: "Nippers R2 (7-family, 69.2% L18 -> 47.5% L39)", color: PALETTE.ai, layers: f.r2_raw.layers, values: f.r2_raw.values, peakLayer: 18, width: 2.6 },
        { label: "Base Qwen3.6", color: PALETTE.muted, layers: f.base_qwen36.layers, values: f.base_qwen36.values, dash: "4 4" },
      ],
      {
        width: 430,
        height: 270,
        pad: { l: 46, r: 16, t: 18, b: 36 },
        xMax: 40,
        yMin: 0.1,
        yMax: 0.96,
        yTicks: [0.143, 0.3, 0.5, 0.7, 0.9],
        xTicks: [0, 10, 20, 30, 40],
        splitLine: 19.5,
        splitLabel: "Nippers L20 Split",
        chanceLine: 0.143,
      }
    );

    renderLineChart(
      document.getElementById("fig4bSvg"),
      document.getElementById("fig4bLegend"),
      [
        { label: "Qwen3.6 vs Qwen4-Max Raw (97.1% peak)", color: PALETTE.forest, layers: f.qwen_self_raw.layers, values: f.qwen_self_raw.values, peakLayer: 16 },
        { label: "Base-PPL Residualized (collapses to 57% to 60%)", color: PALETTE.red, layers: f.qwen_self_ppl_resid.layers, values: f.qwen_self_ppl_resid.values },
      ],
      {
        width: 430,
        height: 270,
        pad: { l: 46, r: 16, t: 18, b: 36 },
        yMin: 0.45,
        yMax: 1.03,
        yTicks: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        xTicks: [0, 10, 20, 30, 39],
        splitLine: 19.5,
        splitLabel: "L20 Split",
        chanceLine: 0.5,
      }
    );
  }

  function appendWrappedSvgLabel(svg, x, y, lines) {
    const t = svgEl("text", { x, y, "text-anchor": "middle", class: "chart-axis-text" });
    lines.forEach((ln, idx) => {
      const ts = svgEl("tspan", { x, dy: idx === 0 ? "0" : "14" }, ln);
      t.appendChild(ts);
    });
    svg.appendChild(t);
  }

  function renderFig5() {
    // 5A: Grouped bars for Full R2 vs Token-only vs Context-only on key behaviors
    const svg5a = document.getElementById("fig5aSvg");
    const leg5a = document.getElementById("fig5aLegend");
    clearEl(svg5a);
    clearEl(leg5a);
    const gp = DATA.tokenhead_and_stability.group_probs;
    const metrics = [
      { label: ["Pre-2026", "Hu P(H)"], vals: [gp["human:pre_infrm"].full_r2[0], gp["human:pre_infrm"].token_only[0], gp["human:pre_infrm"].context_only[0]] },
      { label: ["2026", "Hu P(H)"], vals: [gp["human:2026_post"].full_r2[0], gp["human:2026_post"].token_only[0], gp["human:2026_post"].context_only[0]] },
      { label: ["AI-Assisted", "P(A)"], vals: [gp.ai_assisted.full_r2[1], gp.ai_assisted.token_only[1], gp.ai_assisted.context_only[1]] },
      { label: ["Direct AI", "P(G)"], vals: [gp.ai_generated.full_r2[2], gp.ai_generated.token_only[2], gp.ai_generated.context_only[2]] },
    ];
    const barCols = [PALETTE.forest, PALETTE.ai, PALETTE.assisted];
    const barLbls = ["Full R2 (0.9930 AUROC)", "Token-Only (0.9962 AUROC)", "Context-Only (0.9820 AUROC)"];
    const W = 430, H = 258, pad = { l: 42, r: 14, t: 18, b: 50 };
    svg5a.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const yPx = (v) => pad.t + ch * (1 - v);

    for (const yt of [0, 0.25, 0.5, 0.75, 1.0]) {
      svg5a.appendChild(svgEl("line", { x1: pad.l, y1: yPx(yt), x2: W - pad.r, y2: yPx(yt), class: "chart-grid-line" }));
      svg5a.appendChild(svgEl("text", { x: pad.l - 8, y: yPx(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, yt.toFixed(2)));
    }
    const gWidth = cw / metrics.length;
    const bw = 18;
    metrics.forEach((m, gi) => {
      const gx = pad.l + gi * gWidth + gWidth * 0.5;
      m.vals.forEach((v, bi) => {
        const bx = gx + (bi - 1) * (bw + 3) - bw / 2;
        const by = yPx(v);
        svg5a.appendChild(svgEl("rect", { x: bx, y: by, width: bw, height: Math.max(1, pad.t + ch - by), rx: 3, fill: barCols[bi] }));
      });
      appendWrappedSvgLabel(svg5a, gx, H - 30, m.label);
    });
    barLbls.forEach((lbl, i) => {
      const it = document.createElement("span");
      it.className = "legend-item";
      const d = document.createElement("span");
      d.className = "legend-dot";
      d.style.backgroundColor = barCols[i];
      const s = document.createElement("span");
      s.textContent = lbl;
      it.append(d, s);
      leg5a.appendChild(it);
    });

    // 5B: Stability attack curve
    const svg5b = document.getElementById("fig5bSvg");
    const leg5b = document.getElementById("fig5bLegend");
    clearEl(svg5b);
    clearEl(leg5b);
    const st = DATA.tokenhead_and_stability.stability_attacks;
    const Wb = 430, Hb = 250, pb = { l: 42, r: 16, t: 18, b: 44 };
    const cwb = Wb - pb.l - pb.r, chb = Hb - pb.t - pb.b;
    const yb = (v) => pb.t + chb * (1 - v / 20.0);
    for (const yt of [0, 5, 10, 15, 20]) {
      svg5b.appendChild(svgEl("line", { x1: pb.l, y1: yb(yt), x2: Wb - pb.r, y2: yb(yt), class: "chart-grid-line" }));
      svg5b.appendChild(svgEl("text", { x: pb.l - 8, y: yb(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${yt}%`));
    }
    const xb = (i) => pb.l + (i / (st.length - 1)) * cwb;
    const poly3 = st.map((d, i) => `${xb(i).toFixed(1)},${yb(d.r2_flip_3way).toFixed(1)}`).join(" ");
    const poly1 = st.map((d, i) => `${xb(i).toFixed(1)},${yb(d.r1_flip_3way).toFixed(1)}`).join(" ");
    const polyBin = st.map((d, i) => `${xb(i).toFixed(1)},${yb(d.r2_flip_binary).toFixed(1)}`).join(" ");
    svg5b.appendChild(svgEl("polyline", { fill: "none", stroke: PALETTE.muted, "stroke-width": 2, "stroke-dasharray": "4 4", points: poly1 }));
    svg5b.appendChild(svgEl("polyline", { fill: "none", stroke: PALETTE.ai, "stroke-width": 2.6, points: poly3 }));
    svg5b.appendChild(svgEl("polyline", { fill: "none", stroke: PALETTE.forest, "stroke-width": 2.2, points: polyBin }));
    st.forEach((d, i) => {
      svg5b.appendChild(svgEl("circle", { cx: xb(i), cy: yb(d.r2_flip_3way), r: 4, fill: PALETTE.ai }));
      svg5b.appendChild(svgEl("text", { x: xb(i), y: yb(d.r2_flip_3way) - 9, "text-anchor": "middle", class: "chart-value-label" }, `${d.r2_flip_3way}%`));
      svg5b.appendChild(svgEl("text", { x: xb(i), y: Hb - 14, "text-anchor": "middle", class: "chart-axis-text" }, d.label));
    });
    for (const [lbl, col] of [["R2 3-Way Flips", PALETTE.ai], ["R1 3-Way Flips", PALETTE.muted], ["Binary Flips (0.0%)", PALETTE.forest]]) {
      const it = document.createElement("span");
      it.className = "legend-item";
      const d = document.createElement("span");
      d.className = "legend-dot";
      d.style.backgroundColor = col;
      const s = document.createElement("span");
      s.textContent = lbl;
      it.append(d, s);
      leg5b.appendChild(it);
    }
  }

  function renderFig6() {
    const svg = document.getElementById("fig6Svg");
    const leg = document.getElementById("fig6Legend");
    const cap = document.getElementById("fig6Caption");
    clearEl(svg);
    clearEl(leg);
    const isExperts = fig6Tab === "experts";
    const W = 880, H = isExperts ? 360 : 320, pad = { l: 58, r: 24, t: 24, b: isExperts ? 96 : 56 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;

    if (fig6Tab === "mirage") {
      const layers = DATA.causal_circuit.router_jsd_sampled_layers;
      const jsd = DATA.causal_circuit.router_jsd_base_to_r1;
      const frob = DATA.causal_circuit.phase0_lora_frob_40;
      const xPx = (li) => pad.l + (li / 39) * cw;
      const yJsd = (v) => pad.t + ch * (1 - v / 0.7);
      const yFrob = (v) => pad.t + ch * (1 - v / 16.0);

      for (const yt of [0, 0.2, 0.4, 0.6]) {
        svg.appendChild(svgEl("line", { x1: pad.l, y1: yJsd(yt), x2: W - pad.r, y2: yJsd(yt), class: "chart-grid-line" }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: yJsd(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${yt.toFixed(1)} bits`));
      }
      for (let li = 0; li < 40; li++) {
        const bw = cw / 46;
        const y0 = yFrob(frob[li]);
        svg.appendChild(svgEl("rect", { x: xPx(li) - bw / 2, y: y0, width: bw, height: pad.t + ch - y0, fill: "#f6d4ce", rx: 1.5 }));
      }
      const pts = layers.map((li, i) => `${xPx(li).toFixed(1)},${yJsd(jsd[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { fill: "none", stroke: PALETTE.forest, "stroke-width": 2.8, points: pts }));
      layers.forEach((li, i) => {
        svg.appendChild(svgEl("circle", { cx: xPx(li), cy: yJsd(jsd[i]), r: 4, fill: PALETTE.forest }));
      });
      const sx = xPx(19.5);
      svg.appendChild(svgEl("line", { x1: sx, y1: pad.t, x2: sx, y2: pad.t + ch, stroke: "#151c28", "stroke-dasharray": "4 4", "stroke-width": 1.3 }));
      for (const xt of [0, 10, 17, 19, 20, 30, 39]) {
        svg.appendChild(svgEl("text", { x: xPx(xt), y: H - 24, "text-anchor": "middle", class: "chart-axis-text" }, `L${xt}`));
      }
      for (const [lbl, col] of [["Base -> Nippers Router JSD (bits, spikes 15x in decoder)", PALETTE.forest], ["Trained LoRA Weight Norm (peaks at encoder L17)", "#d94f3d"]]) {
        const it = document.createElement("span");
        it.className = "legend-item";
        const d = document.createElement("span");
        d.className = "legend-dot";
        d.style.backgroundColor = col;
        const s = document.createElement("span");
        s.textContent = lbl;
        it.append(d, s);
        leg.appendChild(it);
      }
      cap.textContent = "Observational routing divergence: LoRA weight norms peak at encoder layer 17, yet routing divergence jumps 15x inside the decoder (L20 to L39). Knockouts show that late decoder shift is a downstream readout.";
      return;
    }

    if (fig6Tab === "lora") {
      const bands = DATA.causal_circuit.lora_bands;
      const yPx = (v) => pad.t + ch * (1 - (v + 0.3) / 0.6); // [-0.30, +0.30]
      for (const yt of [-0.25, -0.15, 0, 0.15, 0.25]) {
        svg.appendChild(svgEl("line", { x1: pad.l, y1: yPx(yt), x2: W - pad.r, y2: yPx(yt), stroke: yt === 0 ? "#151c28" : "#e2e6ee", "stroke-width": yt === 0 ? 1.2 : 1 }));
        svg.appendChild(svgEl("text", { x: pad.l - 10, y: yPx(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${yt > 0 ? "+" : ""}${Math.round(yt * 100)}%`));
      }
      const gW = cw / bands.length;
      const bw = 20;
      const yZero = yPx(0);
      const sx = pad.l + 4 * gW;
      svg.appendChild(svgEl("line", { x1: sx, y1: pad.t, x2: sx, y2: pad.t + ch, stroke: "#151c28", "stroke-dasharray": "4 4", "stroke-width": 1.3 }));
      svg.appendChild(svgEl("text", { x: sx + 8, y: pad.t + 14, class: "chart-axis-text" }, "Encoder <- | -> Decoder (zero effect)"));

      bands.forEach((b, i) => {
        const cx = pad.l + i * gW + gW * 0.5;
        const pairs = [
          [b.ai_dp_g, PALETTE.blue],
          [b.aa_dp_a, PALETTE.assisted],
          [b.h26_ph - 0.577, PALETTE.human],
        ];
        pairs.forEach(([val, col], bi) => {
          const x = cx + (bi - 1) * (bw + 3) - bw / 2;
          const yv = yPx(val);
          const topY = Math.min(yZero, yv);
          const bh = Math.max(1.5, Math.abs(yv - yZero));
          svg.appendChild(svgEl("rect", { x, y: topY, width: bw, height: bh, rx: 3, fill: col }));
        });
        svg.appendChild(svgEl("text", { x: cx, y: H - 24, "text-anchor": "middle", class: "chart-axis-text" }, b.label));
      });
      for (const [lbl, col] of [["Direct AI dP(G)", PALETTE.blue], ["AI-Assisted dP(A)", PALETTE.assisted], ["2026 Formal Human dP(H)", PALETTE.human]]) {
        const it = document.createElement("span");
        it.className = "legend-item";
        const d = document.createElement("span");
        d.className = "legend-dot";
        d.style.backgroundColor = col;
        const s = document.createElement("span");
        s.textContent = lbl;
        it.append(d, s);
        leg.appendChild(it);
      }
      cap.textContent = "Five-layer LoRA ablations (N = 288). Disabling any decoder band (L20 to L39) leaves predictions steady, whereas L10-14 calibrates formal human / AI-Assisted text and L15-19 carries the core AI signal.";
      return;
    }

    // experts tab
    const exps = DATA.causal_circuit.expert_knockouts;
    const yPx = (v) => pad.t + ch * (1 - (v + 0.13) / 0.16); // [-0.13, +0.03]
    for (const yt of [-0.1, -0.05, 0, 0.02]) {
      svg.appendChild(svgEl("line", { x1: pad.l, y1: yPx(yt), x2: W - pad.r, y2: yPx(yt), stroke: yt === 0 ? "#151c28" : "#e2e6ee", "stroke-width": yt === 0 ? 1.2 : 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 10, y: yPx(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${yt > 0 ? "+" : ""}${Math.round(yt * 100)}%`));
    }
    const gW = cw / exps.length;
    const bw = 28;
    const yZero = yPx(0);
    exps.forEach((e, i) => {
      const cx = pad.l + i * gW + gW * 0.5;
      const col = e.kind === "ai_enc" ? PALETTE.ai : e.kind === "ctrl" ? "#7b8698" : PALETTE.human;
      const yv = yPx(e.ai_dp_g);
      const topY = Math.min(yZero, yv);
      const bh = Math.max(2, Math.abs(yv - yZero));
      svg.appendChild(svgEl("rect", { x: cx - bw / 2, y: topY, width: bw, height: bh, rx: 3, fill: col }));
      if (Math.abs(e.ai_dp_g) >= 0.004) {
        svg.appendChild(svgEl("text", { x: cx, y: yv + (e.ai_dp_g < 0 ? 14 : -6), "text-anchor": "middle", class: "chart-value-label" }, `${(e.ai_dp_g * 100).toFixed(1)}%`));
      }
      const labelY = pad.t + ch + 18;
      const txt = svgEl("text", { x: cx, y: labelY, "text-anchor": "end", transform: `rotate(-28 ${cx} ${labelY})`, class: "chart-axis-text" }, e.label);
      svg.appendChild(txt);
    });
    for (const [lbl, col] of [["AI Encoder Experts (causal: up to -10.7% P(G))", PALETTE.ai], ["Matched Random Controls (~0%)", "#7b8698"], ["Decoder Selective Experts (non-causal, <=0.5%)", PALETTE.human]]) {
      const it = document.createElement("span");
      it.className = "legend-item";
      const d = document.createElement("span");
      d.className = "legend-dot";
      d.style.backgroundColor = col;
      const s = document.createElement("span");
      s.textContent = lbl;
      it.append(d, s);
      leg.appendChild(it);
    }
    cap.textContent = "Expert knockouts: zeroing or masking encoder L18:E13 alone shifts AI P(G) by -2.9% (and top-10 AI encoder experts by -10.7%), while masking Human-selective decoder experts (including L38:E141) acts like a random control.";
  }

  function renderSteeringWorkbench() {
    const rows = DATA.causal_circuit.l18_steering;
    const ctrl = document.getElementById("steerControls");
    const wb = document.getElementById("steerWorkbench");
    const note = document.getElementById("steerNote");

    clearEl(ctrl);
    const shortNames = {
      baseline_clean: "Clean",
      steer_L18_erase_rand1d: "Erase Rand 1D",
      steer_L18_erase_probe1d: "Erase Probe 1D",
      steer_L18_erase_diff1d: "Erase Diff 1D",
      steer_L18_erase_top5: "Erase Top-5",
      steer_L18_add_pos1: "Steer +1 (to AI)",
      steer_L18_add_neg1: "Steer -1 (to Human)",
      steer_L18_add_neg2: "Steer -2 (strong Human)",
    };
    rows.forEach((r, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `seg-btn${idx === steerIdx ? " active" : ""}`;
      btn.textContent = shortNames[r.key] || r.label;
      btn.addEventListener("click", () => {
        steerIdx = idx;
        renderSteeringWorkbench();
      });
      ctrl.appendChild(btn);
    });

    const cur = rows[steerIdx];
    clearEl(wb);

    function makeStackedCard(title, meterList) {
      const card = document.createElement("div");
      card.className = "meter-group";
      const h = document.createElement("h4");
      h.className = "subchart-label";
      h.textContent = title;
      card.appendChild(h);
      for (const m of meterList) {
        const row = document.createElement("div");
        row.className = "meter-row";
        const head = document.createElement("div");
        head.className = "meter-head";
        const l = document.createElement("span");
        l.textContent = m.label;
        const r = document.createElement("span");
        r.style.fontWeight = "600";
        r.textContent = m.valueText;
        head.append(l, r);

        const track = document.createElement("div");
        track.className = "meter-track";
        for (const [pct, col] of m.segments) {
          const seg = document.createElement("div");
          seg.className = "meter-seg";
          seg.style.width = `${Math.max(0, Math.min(100, pct))}%`;
          seg.style.backgroundColor = col;
          track.appendChild(seg);
        }
        row.append(head, track);
        card.appendChild(row);
      }
      return card;
    }

    const verdicts = makeStackedCard(`TokenHead Verdicts (Binary AUROC: ${cur.auroc.toFixed(4)})`, [
      {
        label: "Real Human Documents",
        valueText: `H ${(cur.human_probs[0] * 100).toFixed(1)}% | A ${(cur.human_probs[1] * 100).toFixed(1)}% | G ${(cur.human_probs[2] * 100).toFixed(1)}%`,
        segments: [
          [cur.human_probs[0] * 100, PALETTE.human],
          [cur.human_probs[1] * 100, PALETTE.assisted],
          [cur.human_probs[2] * 100, PALETTE.ai],
        ],
      },
      {
        label: "Direct AI Documents",
        valueText: `H ${(cur.ai_probs[0] * 100).toFixed(1)}% | A ${(cur.ai_probs[1] * 100).toFixed(1)}% | G ${(cur.ai_probs[2] * 100).toFixed(1)}%`,
        segments: [
          [cur.ai_probs[0] * 100, PALETTE.human],
          [cur.ai_probs[1] * 100, PALETTE.assisted],
          [cur.ai_probs[2] * 100, PALETTE.ai],
        ],
      },
    ]);

    const scaleRouter = (pct) => (pct / 12.5) * 100; // 12.5% = 1/8 active experts = 100% of tokens!
    const routing = makeStackedCard("Downstream L37-L38 Decoder Routing (% of tokens; 12.5% = 100%)", [
      {
        label: "AI Docs -> L38:E88 (AI expert)",
        valueText: `${cur.ai_router_pct.L38_E88.toFixed(2)}%`,
        segments: [[scaleRouter(cur.ai_router_pct.L38_E88), PALETTE.blue]],
      },
      {
        label: "AI Docs -> L38:E141 (Human switch)",
        valueText: `${cur.ai_router_pct.L38_E141.toFixed(2)}%`,
        segments: [[scaleRouter(cur.ai_router_pct.L38_E141), PALETTE.human]],
      },
      {
        label: "Human Docs -> L38:E88 (AI expert)",
        valueText: `${cur.human_router_pct.L38_E88.toFixed(2)}%`,
        segments: [[scaleRouter(cur.human_router_pct.L38_E88), PALETTE.ai]],
      },
      {
        label: "Human Docs -> L38:E141 (Human switch)",
        valueText: `${cur.human_router_pct.L38_E141.toFixed(2)}%`,
        segments: [[scaleRouter(cur.human_router_pct.L38_E141), PALETTE.human]],
      },
    ]);

    wb.append(verdicts, routing);
    note.textContent = `${cur.label}: ${cur.note}.`;
  }

  function renderFig8() {
    const svg8a = document.getElementById("fig8aSvg");
    const leg8a = document.getElementById("fig8aLegend");
    const svg8b = document.getElementById("fig8bSvg");
    const leg8b = document.getElementById("fig8bLegend");
    clearEl(svg8a);
    clearEl(leg8a);
    clearEl(svg8b);
    clearEl(leg8b);

    const rows = [
      { label: ["LLM", "Paraphrase"], probs: DATA.humanizers.audit_summary[1].r2_probs, rt: DATA.humanizers.audit_summary[1].router_pct },
      { label: ["Pure Typos:", "Mild"], probs: DATA.humanizers.counterfactual_typos[1].probs, rt: DATA.humanizers.counterfactual_typos[1].router_pct },
      { label: ["Pure Typos:", "Heavy"], probs: DATA.humanizers.counterfactual_typos[2].probs, rt: DATA.humanizers.counterfactual_typos[2].router_pct },
      { label: ["External", "Humanizers"], probs: DATA.humanizers.audit_summary[2].r2_probs, rt: DATA.humanizers.audit_summary[2].router_pct },
    ];

    const W = 430, H = 278, pad = { l: 42, r: 14, t: 18, b: 54 };
    svg8a.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg8b.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const yP = (v) => pad.t + ch * (1 - v);
    for (const yt of [0, 0.25, 0.5, 0.75, 1.0]) {
      svg8a.appendChild(svgEl("line", { x1: pad.l, y1: yP(yt), x2: W - pad.r, y2: yP(yt), class: "chart-grid-line" }));
      svg8a.appendChild(svgEl("text", { x: pad.l - 8, y: yP(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${Math.round(yt * 100)}%`));
    }
    const gW = cw / rows.length, bw = 18;
    const colsA = [PALETTE.human, PALETTE.assisted, PALETTE.ai];
    rows.forEach((r, gi) => {
      const cx = pad.l + gi * gW + gW * 0.5;
      r.probs.forEach((v, bi) => {
        const x = cx + (bi - 1) * (bw + 3) - bw / 2;
        const yv = yP(v);
        svg8a.appendChild(svgEl("rect", { x, y: yv, width: bw, height: Math.max(1, pad.t + ch - yv), rx: 3, fill: colsA[bi] }));
      });
      appendWrappedSvgLabel(svg8a, cx, H - 30, r.label);
    });
    for (const [lbl, col] of [["P(Human)", PALETTE.human], ["P(Assisted)", PALETTE.assisted], ["P(Generated)", PALETTE.ai]]) {
      const it = document.createElement("span");
      it.className = "legend-item";
      const d = document.createElement("span");
      d.className = "legend-dot";
      d.style.backgroundColor = col;
      const s = document.createElement("span");
      s.textContent = lbl;
      it.append(d, s);
      leg8a.appendChild(it);
    }

    // 8B router curves across the same 4 conditions
    const yR = (v) => pad.t + ch * (1 - v / 14.0);
    for (const yt of [0, 4, 8, 12]) {
      svg8b.appendChild(svgEl("line", { x1: pad.l, y1: yR(yt), x2: W - pad.r, y2: yR(yt), class: "chart-grid-line" }));
      svg8b.appendChild(svgEl("text", { x: pad.l - 8, y: yR(yt) + 4, "text-anchor": "end", class: "chart-axis-text" }, `${yt}%`));
    }
    const xR = (i) => pad.l + ((i + 0.5) / rows.length) * cw;
    const series8b = [
      ["L18:E13 (AI Enc)", "L18_E13", PALETTE.ai],
      ["L38:E88 (AI Dec)", "L38_E88", PALETTE.blue],
      ["L37:E156 (Hu Dec)", "L37_E156", PALETTE.human],
      ["L38:E141 (Hu-only Dec)", "L38_E141", PALETTE.assisted],
    ];
    for (const [lbl, rk, col] of series8b) {
      const pts = rows.map((r, i) => `${xR(i).toFixed(1)},${yR(r.rt[rk]).toFixed(1)}`).join(" ");
      svg8b.appendChild(svgEl("polyline", { fill: "none", stroke: col, "stroke-width": 2.3, points: pts }));
      rows.forEach((r, i) => {
        svg8b.appendChild(svgEl("circle", { cx: xR(i), cy: yR(r.rt[rk]), r: 3.8, fill: col }));
      });
      const it = document.createElement("span");
      it.className = "legend-item";
      const d = document.createElement("span");
      d.className = "legend-dot";
      d.style.backgroundColor = col;
      const s = document.createElement("span");
      s.textContent = lbl;
      it.append(d, s);
      leg8b.appendChild(it);
    }
    rows.forEach((r, i) => {
      appendWrappedSvgLabel(svg8b, xR(i), H - 30, r.label);
    });
  }

  function updatePlayButtonIcon(btn, playing) {
    btn.innerHTML = playing
      ? '<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><rect x="2.5" y="2" width="3" height="10" rx="0.8"/><rect x="8.5" y="2" width="3" height="10" rx="0.8"/></svg>'
      : '<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><polygon points="3,2 12,7 3,12"/></svg>';
  }

  function tickAnimation(ts) {
    if (!heroLastTs) heroLastTs = ts;
    const dt = Math.min(0.05, (ts - heroLastTs) / 1000);
    heroLastTs = ts;

    if (heroPlaying && DATA) {
      heroLayerPos += heroAnimDir * dt * 2.1;
      if (heroLayerPos <= 0) {
        heroLayerPos = 0;
        heroAnimDir = 1;
      } else if (heroLayerPos >= DATA.meta.pca_layers.length - 1) {
        heroLayerPos = DATA.meta.pca_layers.length - 1;
        heroAnimDir = -1;
      }
      renderHeroFrame();
    }

    if (modalOpen && modalPlaying && DATA) {
      const maxIdx = (modalProjMode === "tsne" ? DATA.meta.strip_layers.length : DATA.meta.pca_layers.length) - 1;
      modalLayerPos += modalAnimDir * dt * (modalProjMode === "tsne" ? 1.1 : 2.1);
      if (modalLayerPos <= 0) {
        modalLayerPos = 0;
        modalAnimDir = 1;
      } else if (modalLayerPos >= maxIdx) {
        modalLayerPos = maxIdx;
        modalAnimDir = -1;
      }
      renderModalFrame();
    }
    requestAnimationFrame(tickAnimation);
  }

  function setModalState(open) {
    const modal = document.getElementById("explorerModal");
    modalOpen = open;
    modal.classList.toggle("open", open);
    modal.setAttribute("aria-hidden", String(!open));
    document.body.style.overflow = open ? "hidden" : "";
    if (open) {
      renderModalLegend();
      renderModalFrame();
    }
  }

  function openExplorerPreset({ proj, color, layer, filter }) {
    const modalPlayBtn = document.getElementById("modalPlayBtn");
    const modalSlider = document.getElementById("modalLayerSlider");
    modalPlaying = false;
    updatePlayButtonIcon(modalPlayBtn, false);
    modalProjMode = proj;
    modalColorMode = color;
    modalFilter = filter || null;
    modalHoverIdx = null;
    modalView.zoom = 1;
    modalView.panX = 0;
    modalView.panY = 0;

    document.querySelectorAll("[data-modal-proj]").forEach((b) => b.classList.toggle("active", b.dataset.modalProj === modalProjMode));
    document.querySelectorAll("[data-modal-color]").forEach((b) => b.classList.toggle("active", b.dataset.modalColor === modalColorMode));

    const layers = modalProjMode === "tsne" ? DATA.meta.strip_layers : DATA.meta.pca_layers;
    const maxIdx = layers.length - 1;
    modalSlider.max = String(maxIdx);
    const idx = layers.indexOf(layer);
    modalLayerPos = idx >= 0 ? idx : maxIdx;
    modalSlider.value = String(modalLayerPos);
    setModalState(true);
  }

  function wireInteractions() {
    // Scroll header surface
    const header = document.getElementById("siteHeader");
    const onScroll = () => header.classList.toggle("scrolled", window.scrollY > 48);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // Hero controls
    const heroPlayBtn = document.getElementById("heroPlayBtn");
    updatePlayButtonIcon(heroPlayBtn, heroPlaying);
    heroPlayBtn.addEventListener("click", () => {
      heroPlaying = !heroPlaying;
      updatePlayButtonIcon(heroPlayBtn, heroPlaying);
    });

    document.getElementById("heroLayerSlider").addEventListener("input", (ev) => {
      heroPlaying = false;
      updatePlayButtonIcon(heroPlayBtn, false);
      heroLayerPos = parseFloat(ev.target.value);
      renderHeroFrame();
    });

    document.querySelectorAll("[data-hero-color]").forEach((btn) => {
      btn.addEventListener("click", () => {
        heroColorMode = btn.dataset.heroColor;
        heroFilter = null;
        document.querySelectorAll("[data-hero-color]").forEach((b) => b.classList.toggle("active", b === btn));
        renderHeroLegend();
        renderHeroFrame();
      });
    });

    // Fig 2 toggle
    document.querySelectorAll("[data-fig2-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        fig2Mode = btn.dataset.fig2Mode;
        document.querySelectorAll("[data-fig2-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFig2();
      });
    });

    // Strip controls
    document.querySelectorAll("[data-strip-proj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stripProjMode = btn.dataset.stripProj;
        document.querySelectorAll("[data-strip-proj]").forEach((b) => b.classList.toggle("active", b === btn));
        renderStrip();
      });
    });

    document.querySelectorAll("[data-strip-color]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stripColorMode = btn.dataset.stripColor;
        document.querySelectorAll("[data-strip-color]").forEach((b) => b.classList.toggle("active", b === btn));
        renderStrip();
      });
    });

    // Horseshoe Compare controls
    document.querySelectorAll("[data-horseshoe-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        horseshoeLayer = Number(btn.dataset.horseshoeLayer);
        document.querySelectorAll("[data-horseshoe-layer]").forEach((b) => b.classList.toggle("active", b === btn));
        renderHorseshoeCompare();
      });
    });

    document.querySelectorAll("[data-horseshoe-proj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        horseshoeProj = btn.dataset.horseshoeProj;
        horseshoeView.zoom = 1;
        horseshoeView.panX = 0;
        horseshoeView.panY = 0;
        document.querySelectorAll("[data-horseshoe-proj]").forEach((b) => b.classList.toggle("active", b === btn));
        renderHorseshoeCompare();
      });
    });

    document.getElementById("horseshoeZoomIn")?.addEventListener("click", () => {
      stepZoom(horseshoeView, 1.4);
      renderHorseshoeCompare();
    });
    document.getElementById("horseshoeZoomOut")?.addEventListener("click", () => {
      stepZoom(horseshoeView, 1 / 1.4);
      renderHorseshoeCompare();
    });
    document.getElementById("horseshoeZoomReset")?.addEventListener("click", () => {
      horseshoeView.zoom = 1;
      horseshoeView.panX = 0;
      horseshoeView.panY = 0;
      horseshoeFilter = null;
      renderHorseshoeLegend();
      renderHorseshoeCompare();
    });
    document.getElementById("horseshoeExpand")?.addEventListener("click", () => {
      openExplorerPreset({ proj: horseshoeProj, color: "simplex", layer: horseshoeLayer, filter: horseshoeFilter });
    });

    // Model-Family Compare controls
    document.querySelectorAll("[data-family-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        familyLayer = Number(btn.dataset.familyLayer);
        document.querySelectorAll("[data-family-layer]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFamilyCompare();
      });
    });

    document.querySelectorAll("[data-family-proj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        familyProj = btn.dataset.familyProj;
        familyView.zoom = 1;
        familyView.panX = 0;
        familyView.panY = 0;
        document.querySelectorAll("[data-family-proj]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFamilyCompare();
      });
    });

    document.getElementById("familyZoomIn")?.addEventListener("click", () => {
      stepZoom(familyView, 1.4);
      renderFamilyCompare();
    });
    document.getElementById("familyZoomOut")?.addEventListener("click", () => {
      stepZoom(familyView, 1 / 1.4);
      renderFamilyCompare();
    });
    document.getElementById("familyZoomReset")?.addEventListener("click", () => {
      familyView.zoom = 1;
      familyView.panX = 0;
      familyView.panY = 0;
      familyFilter = null;
      renderFamilyLegend();
      renderFamilyCompare();
    });
    document.getElementById("familyExpand")?.addEventListener("click", () => {
      openExplorerPreset({ proj: familyProj, color: "family", layer: familyLayer, filter: familyFilter });
    });

    // Fig 6 tabs
    document.querySelectorAll("[data-fig6-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        fig6Tab = btn.dataset.fig6Tab;
        document.querySelectorAll("[data-fig6-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFig6();
      });
    });

    // Lightbox for reference Pangram images
    const lightbox = document.getElementById("imgLightbox");
    const lightboxImg = document.getElementById("lightboxImg");
    const lightboxCap = document.getElementById("lightboxCaption");
    const closeLightbox = () => {
      if (!lightbox) return;
      lightbox.classList.remove("open");
      lightbox.setAttribute("aria-hidden", "true");
      document.body.style.overflow = modalOpen ? "hidden" : "";
    };
    document.querySelectorAll("[data-lightbox-src]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!lightbox || !lightboxImg) return;
        lightboxImg.src = el.dataset.lightboxSrc;
        lightboxCap.textContent = el.dataset.lightboxCaption || "";
        lightbox.classList.add("open");
        lightbox.setAttribute("aria-hidden", "false");
        document.body.style.overflow = "hidden";
      });
    });
    document.getElementById("closeImgLightbox")?.addEventListener("click", closeLightbox);
    lightbox?.addEventListener("click", (ev) => {
      if (ev.target === lightbox) closeLightbox();
    });

    // Modal triggers & controls
    const modalPlayBtn = document.getElementById("modalPlayBtn");
    document.getElementById("openExplorerHero").addEventListener("click", () => setModalState(true));
    document.getElementById("openExplorerTop").addEventListener("click", () => setModalState(true));
    document.getElementById("closeExplorerModal").addEventListener("click", () => setModalState(false));
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (lightbox?.classList.contains("open")) closeLightbox();
        else if (modalOpen) setModalState(false);
      }
    });

    modalPlayBtn.addEventListener("click", () => {
      modalPlaying = !modalPlaying;
      updatePlayButtonIcon(modalPlayBtn, modalPlaying);
    });

    const modalSlider = document.getElementById("modalLayerSlider");
    modalSlider.addEventListener("input", (ev) => {
      modalPlaying = false;
      updatePlayButtonIcon(modalPlayBtn, false);
      modalLayerPos = parseFloat(ev.target.value);
      renderModalFrame();
    });

    document.querySelectorAll("[data-modal-proj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        modalProjMode = btn.dataset.modalProj;
        modalView.zoom = 1;
        modalView.panX = 0;
        modalView.panY = 0;
        document.querySelectorAll("[data-modal-proj]").forEach((b) => b.classList.toggle("active", b === btn));
        const maxIdx = (modalProjMode === "tsne" ? DATA.meta.strip_layers.length : DATA.meta.pca_layers.length) - 1;
        modalSlider.max = String(maxIdx);
        modalLayerPos = maxIdx;
        renderModalFrame();
      });
    });

    document.querySelectorAll("[data-modal-color]").forEach((btn) => {
      btn.addEventListener("click", () => {
        modalColorMode = btn.dataset.modalColor;
        modalFilter = null;
        document.querySelectorAll("[data-modal-color]").forEach((b) => b.classList.toggle("active", b === btn));
        renderModalLegend();
        renderModalFrame();
      });
    });

    document.getElementById("modalZoomIn")?.addEventListener("click", () => {
      stepZoom(modalView, 1.4);
      renderModalFrame();
    });
    document.getElementById("modalZoomOut")?.addEventListener("click", () => {
      stepZoom(modalView, 1 / 1.4);
      renderModalFrame();
    });
    document.getElementById("modalZoomReset")?.addEventListener("click", () => {
      modalView.zoom = 1;
      modalView.panX = 0;
      modalView.panY = 0;
      modalFilter = null;
      renderModalLegend();
      renderModalFrame();
    });

    const heroCanvas = document.getElementById("heroCanvas");
    const modalCanvas = document.getElementById("modalCanvas");
    const horseshoeCanvas = document.getElementById("nippersL39HorseshoeCanvas");
    const familyCanvas = document.getElementById("nippersL39FamilyCanvas");

    attachScatterTooltip(heroCanvas, () => heroScreenPts, () => heroColorMode, (idx) => {
      heroHoverIdx = idx;
      if (!heroPlaying) renderHeroFrame();
    });
    attachScatterTooltip(modalCanvas, () => modalScreenPts, () => modalColorMode, (idx) => {
      modalHoverIdx = idx;
      if (!modalPlaying) renderModalFrame();
    });
    attachCanvasPan(modalCanvas, modalView, renderModalFrame);

    if (horseshoeCanvas) {
      attachScatterTooltip(horseshoeCanvas, () => horseshoeScreenPts, () => "simplex", (idx) => {
        horseshoeHoverIdx = idx;
        renderHorseshoeCompare();
      });
      attachCanvasPan(horseshoeCanvas, horseshoeView, renderHorseshoeCompare);
    }

    if (familyCanvas) {
      attachScatterTooltip(familyCanvas, () => familyScreenPts, () => "family", (idx) => {
        familyHoverIdx = idx;
        renderFamilyCompare();
      });
      attachCanvasPan(familyCanvas, familyView, renderFamilyCompare);
    }

    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (!DATA) return;
        renderHeroFrame();
        renderStrip();
        renderHorseshoeCompare();
        renderFamilyCompare();
        renderModalFrame();
      }, 90);
    });
  }

  async function init() {
    const resp = await fetch("data/site_data.json");
    if (!resp.ok) throw new Error(`Failed to load site_data.json (${resp.status})`);
    DATA = await resp.json();

    renderHeroLegend();
    renderHeroFrame();
    renderFig2();
    renderStrip();
    renderHorseshoeLegend();
    renderHorseshoeCompare();
    renderFig4();
    renderFamilyLegend();
    renderFamilyCompare();
    renderFig5();
    renderFig6();
    renderSteeringWorkbench();
    renderFig8();
    wireInteractions();
    requestAnimationFrame(tickAnimation);
  }

  init().catch((err) => {
    console.error("Failed to initialize Nippers Space:", err);
  });
})();
