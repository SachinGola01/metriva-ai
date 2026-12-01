(function () {
  "use strict";

  function escapeText(str) {
    return String(str == null ? "" : str);
  }

  function svgEl(tag, attrs, textContent) {
    var el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        el.setAttribute(k, String(attrs[k]));
      });
    }
    if (textContent !== undefined) {
      el.textContent = escapeText(textContent);
    }
    return el;
  }

  var tip = document.getElementById("metriva-tooltip");
  function showTip(evt, msg) {
    if (!tip) return;
    tip.textContent = msg;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 260, evt.clientX + 12) + "px";
    tip.style.top = Math.max(8, evt.clientY - 28) + "px";
  }
  function hideTip() {
    if (tip) tip.style.display = "none";
  }

  function statusColor(val) {
    if (val >= 85) return "#059669";
    if (val >= 70) return "#16a34a";
    if (val >= 50) return "#d97706";
    if (val >= 30) return "#ea580c";
    return "#dc2626";
  }

  function renderGauge(container, chart) {
    var val = typeof chart.value === "number" ? chart.value : 0;
    var pct = Math.max(0, Math.min(100, val));
    var col = statusColor(pct);
    var svg = svgEl("svg", { viewBox: "0 0 260 140", width: "100%", role: "img", "aria-label": chart.title });
    var r = 90, cx = 130, cy = 112;
    var track = "M " + (cx - r) + " " + cy + " A " + r + " " + r + " 0 0 1 " + (cx + r) + " " + cy;
    svg.appendChild(svgEl("path", { d: track, fill: "none", stroke: "#cbd5e1", "stroke-width": 18, "stroke-linecap": "round" }));
    var angle = Math.PI * (1 - pct / 100);
    var ex = cx + r * Math.cos(angle);
    var ey = cy - r * Math.sin(angle);
    var arc = "M " + (cx - r) + " " + cy + " A " + r + " " + r + " 0 0 1 " + ex.toFixed(1) + " " + ey.toFixed(1);
    svg.appendChild(svgEl("path", { d: arc, fill: "none", stroke: col, "stroke-width": 18, "stroke-linecap": "round" }));
    svg.appendChild(svgEl("text", { x: cx, y: cy - 16, "text-anchor": "middle", "font-size": 26, "font-weight": 700, fill: "currentColor" }, pct.toFixed(1)));
    svg.appendChild(svgEl("text", { x: cx, y: cy + 8, "text-anchor": "middle", "font-size": 12, fill: "#64748b" }, "of 100 (" + ((chart.metadata && chart.metadata.status) || "").toUpperCase() + ")"));
    container.appendChild(svg);
  }

  function renderBars(container, chart) {
    var labels = chart.labels || [];
    var series = chart.series || [];
    if (!labels.length || !series.length) return;
    var rowH = 26, padL = 135, padR = 56, padT = 10, padB = 14, width = 460;
    var height = padT + padB + labels.length * rowH;
    var allVals = [];
    series.forEach(function (s) {
      (s.values || []).forEach(function (v) { if (typeof v === "number") allVals.push(v); });
    });
    var maxV = typeof chart.max_value === "number" ? chart.max_value : Math.max(1e-6, Math.max.apply(null, allVals.length ? allVals : [1]));
    var minV = typeof chart.min_value === "number" ? chart.min_value : Math.min(0, Math.min.apply(null, allVals.length ? allVals : [0]));
    var span = Math.max(1e-6, maxV - minV);
    var svg = svgEl("svg", { viewBox: "0 0 " + width + " " + height, width: "100%", role: "img", "aria-label": chart.title });
    var colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"];

    labels.forEach(function (lbl, idx) {
      var y = padT + idx * rowH;
      var shortLbl = lbl.length > 20 ? lbl.slice(0, 18) + "…" : lbl;
      svg.appendChild(svgEl("text", { x: padL - 6, y: y + 15, "text-anchor": "end", "font-size": 11, fill: "currentColor" }, shortLbl));
      var subH = Math.max(8, Math.floor((rowH - 6) / series.length));
      series.forEach(function (s, sIdx) {
        var v = (s.values || [])[idx];
        var barY = y + 3 + sIdx * subH;
        if (typeof v !== "number") {
          svg.appendChild(svgEl("text", { x: padL + 4, y: barY + 11, "font-size": 10, fill: "#64748b" }, "unavailable"));
          return;
        }
        var bw = Math.max(2, ((v - minV) / span) * (width - padL - padR));
        var rect = svgEl("rect", {
          x: padL,
          y: barY,
          width: bw.toFixed(1),
          height: subH - 2,
          rx: 3,
          fill: colors[sIdx % colors.length]
        });
        rect.addEventListener("mousemove", function (e) {
          showTip(e, lbl + " (" + (s.name || "Value") + "): " + v.toFixed(4).replace(/\.?0+$/, ""));
        });
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", { x: padL + bw + 5, y: barY + subH - 4, "font-size": 10, fill: "currentColor" }, v.toFixed(2).replace(/\.?0+$/, "")));
      });
    });
    container.appendChild(svg);
  }

  function renderHeatmap(container, chart) {
    var mat = chart.matrix || [];
    var lbls = chart.matrix_labels || [];
    var n = mat.length;
    if (!n) return;
    var cell = Math.min(54, Math.max(32, Math.floor(220 / n)));
    var pad = 68;
    var size = pad + n * cell + 16;
    var maxCell = 1;
    mat.forEach(function (row) { row.forEach(function (v) { if (v > maxCell) maxCell = v; }); });
    var svg = svgEl("svg", { viewBox: "0 0 " + size + " " + size, width: "100%", style: "max-width:340px", role: "img", "aria-label": chart.title });

    mat.forEach(function (row, rIdx) {
      svg.appendChild(svgEl("text", { x: pad - 6, y: pad + rIdx * cell + cell / 2 + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }, "T:" + (lbls[rIdx] || rIdx)));
      row.forEach(function (val, cIdx) {
        if (rIdx === 0) {
          svg.appendChild(svgEl("text", { x: pad + cIdx * cell + cell / 2, y: pad - 8, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }, "P:" + (lbls[cIdx] || cIdx)));
        }
        var alpha = (0.12 + 0.78 * (val / maxCell)).toFixed(2);
        var rect = svgEl("rect", {
          x: pad + cIdx * cell,
          y: pad + rIdx * cell,
          width: cell - 2,
          height: cell - 2,
          rx: 4,
          fill: "rgba(37, 99, 235, " + alpha + ")"
        });
        rect.addEventListener("mousemove", function (e) {
          showTip(e, "True=" + (lbls[rIdx] || rIdx) + ", Pred=" + (lbls[cIdx] || cIdx) + ": " + val);
        });
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        svg.appendChild(svgEl("text", {
          x: pad + cIdx * cell + cell / 2 - 1,
          y: pad + rIdx * cell + cell / 2 + 4,
          "text-anchor": "middle",
          "font-size": 11,
          "font-weight": 600,
          fill: (val / maxCell) > 0.5 ? "#ffffff" : "currentColor"
        }, String(val)));
      });
    });
    container.appendChild(svg);
  }

  function renderLine(container, chart) {
    var series = chart.series || [];
    if (!series.length) return;
    var W = 420, H = 220, pL = 44, pR = 16, pT = 14, pB = 34;
    var xs = [], ys = [];
    series.forEach(function (s) {
      (s.x || []).forEach(function (v) { if (typeof v === "number") xs.push(v); });
      (s.y || []).forEach(function (v) { if (typeof v === "number") ys.push(v); });
    });
    if (!xs.length || !ys.length) return;
    var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    var minY = typeof chart.min_value === "number" ? chart.min_value : Math.min.apply(null, ys);
    var maxY = typeof chart.max_value === "number" ? chart.max_value : Math.max.apply(null, ys);
    var spanX = Math.max(1e-6, maxX - minX), spanY = Math.max(1e-6, maxY - minY);
    var sx = function (x) { return pL + ((x - minX) / spanX) * (W - pL - pR); };
    var sy = function (y) { return H - pB - ((y - minY) / spanY) * (H - pT - pB); };

    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: "100%", role: "img", "aria-label": chart.title });
    svg.appendChild(svgEl("line", { x1: pL, y1: H - pB, x2: W - pR, y2: H - pB, stroke: "#94a3b8" }));
    svg.appendChild(svgEl("line", { x1: pL, y1: pT, x2: pL, y2: H - pB, stroke: "#94a3b8" }));
    svg.appendChild(svgEl("text", { x: W / 2, y: H - 6, "text-anchor": "middle", "font-size": 10, fill: "#64748b" }, chart.x_label || ""));
    svg.appendChild(svgEl("text", { x: 10, y: pT + 8, "font-size": 10, fill: "#64748b" }, maxY.toFixed(2)));
    svg.appendChild(svgEl("text", { x: 10, y: H - pB, "font-size": 10, fill: "#64748b" }, minY.toFixed(2)));

    var colors = ["#2563eb", "#059669", "#dc2626"];
    series.forEach(function (s, idx) {
      var pts = [];
      var sxVals = s.x || [], syVals = s.y || [];
      for (var i = 0; i < Math.min(sxVals.length, syVals.length); i++) {
        pts.push(sx(sxVals[i]).toFixed(1) + "," + sy(syVals[i]).toFixed(1));
      }
      var polyAttrs = {
        fill: "none",
        stroke: s.dashed ? "#94a3b8" : colors[idx % colors.length],
        "stroke-width": s.dashed ? 1.5 : 2.3,
        points: pts.join(" ")
      };
      if (s.dashed) polyAttrs["stroke-dasharray"] = "5,4";
      svg.appendChild(svgEl("polyline", polyAttrs));
      if (!s.dashed) {
        for (var j = 0; j < Math.min(sxVals.length, syVals.length); j++) {
          (function (pxv, pyv) {
            var dot = svgEl("circle", { cx: sx(pxv).toFixed(1), cy: sy(pyv).toFixed(1), r: 3, fill: colors[idx % colors.length] });
            dot.addEventListener("mousemove", function (e) {
              showTip(e, (s.name || "Point") + ": (" + pxv.toFixed(3) + ", " + pyv.toFixed(3) + ")");
            });
            dot.addEventListener("mouseleave", hideTip);
            svg.appendChild(dot);
          })(sxVals[j], syVals[j]);
        }
      }
    });
    container.appendChild(svg);
  }

  function renderAllCharts() {
    var nodes = document.querySelectorAll("[data-chart-json]");
    nodes.forEach(function (node) {
      var raw = node.getAttribute("data-chart-json");
      if (!raw) return;
      var chart = JSON.parse(raw);
      if (chart.status !== "available") return;
      if (chart.chart_type === "gauge") renderGauge(node, chart);
      else if (chart.chart_type === "heatmap") renderHeatmap(node, chart);
      else if (chart.chart_type === "line") renderLine(node, chart);
      else renderBars(node, chart);
    });
  }

  window.metrivaToggleTheme = function () {
    var root = document.documentElement;
    var cur = root.getAttribute("data-theme") || "light";
    root.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  };

  window.metrivaFilterRecommendations = function () {
    var search = (document.getElementById("rec-search") || {}).value || "";
    var prio = (document.getElementById("rec-priority") || {}).value || "all";
    var sortMode = (document.getElementById("rec-sort") || {}).value || "priority";
    var container = document.getElementById("rec-list");
    if (!container) return;
    var items = Array.prototype.slice.call(container.querySelectorAll(".rec-item"));
    var q = search.trim().toLowerCase();
    items.sort(function (a, b) {
      if (sortMode === "category") {
        return (a.getAttribute("data-category") || "").localeCompare(b.getAttribute("data-category") || "");
      }
      return Number(a.getAttribute("data-rank") || 0) - Number(b.getAttribute("data-rank") || 0);
    });
    items.forEach(function (el) {
      container.appendChild(el);
      var p = (el.getAttribute("data-priority") || "").toLowerCase();
      var txt = (el.textContent || "").toLowerCase();
      var show = (prio === "all" || p === prio) && (!q || txt.indexOf(q) !== -1);
      el.style.display = show ? "" : "none";
    });
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderAllCharts);
  } else {
    renderAllCharts();
  }
})();
