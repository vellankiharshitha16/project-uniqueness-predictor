/**
 * Theme-aware monochromatic & muted-bronze SVG charts.
 * Uses CSS custom properties so Day (Warm Porcelain) and Night (Midnight Graphite)
 * themes apply dynamically without hardcoded colors.
 */
(function (window) {
  "use strict";

  function escapeXml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function truncateLabel(text, maxLen = 26) {
    if (!text) return "";
    return text.length > maxLen ? `${text.slice(0, maxLen - 3)}...` : text;
  }

  function renderEmptyChart(container, message) {
    container.innerHTML = `<div class="muted-text" style="font-size: 12.5px; text-align:center; padding: 24px 12px;">${escapeXml(message)}</div>`;
  }

  function renderTopMatchesChart(container, matches) {
    if (!matches || matches.length === 0) {
      renderEmptyChart(container, "No matching reference projects available to visualize.");
      return;
    }

    const rowHeight = 38;
    const padTop = 10;
    const padBottom = 14;
    const labelWidth = 178;
    const barAreaWidth = 244;
    const rightPad = 56;
    const width = labelWidth + barAreaWidth + rightPad;
    const height = padTop + matches.length * rowHeight + padBottom;

    const rowsSvg = matches
      .map((m, idx) => {
        const y = padTop + idx * rowHeight;
        const pct = Math.max(0, Math.min(100, Number(m.similarity_percentage || 0)));
        const barW = (pct / 100) * barAreaWidth;
        const label = escapeXml(truncateLabel(`${m.project_id}: ${m.project_title}`, 26));
        const fullTitle = escapeXml(`${m.project_id}: ${m.project_title} (${pct.toFixed(1)}%)`);
        return `
          <g transform="translate(0, ${y})">
            <title>${fullTitle}</title>
            <text x="0" y="16" fill="var(--text-secondary)" font-size="11" font-family="Inter, sans-serif">${label}</text>
            <rect x="${labelWidth}" y="4" width="${barAreaWidth}" height="15" rx="2" fill="var(--chart-track)" stroke="var(--border)" stroke-width="1"/>
            <rect class="chart-bar-rect" x="${labelWidth}" y="4" width="${barW.toFixed(1)}" height="15" rx="2" fill="var(--chart-bar)"/>
            <text x="${labelWidth + barAreaWidth + 8}" y="16" fill="var(--text-primary)" font-size="11" font-weight="500" font-family="JetBrains Mono, monospace">${pct.toFixed(1)}%</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="chart-legend" aria-hidden="true">
        <span class="legend-item"><span class="legend-swatch"></span>Combined TF-IDF Similarity</span>
        <span class="legend-item"><span class="legend-swatch legend-swatch-muted"></span>Scale 0–100%</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Similarity comparison bar chart">
        ${rowsSvg}
      </svg>
    `;
  }

  function renderDistributionChart(container, buckets, referenceCount) {
    if (!referenceCount || referenceCount < 3 || !buckets || buckets.length === 0) {
      renderEmptyChart(
        container,
        "Similarity distribution requires at least 3 reference projects in the corpus."
      );
      return;
    }

    const maxCount = Math.max(1, ...buckets.map((b) => Number(b.count || 0)));
    const width = 480;
    const height = 195;
    const padLeft = 34;
    const padRight = 16;
    const padTop = 22;
    const padBottom = 36;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const slotW = plotW / buckets.length;
    const barW = Math.min(42, slotW * 0.62);

    const gridLines = [0, 0.5, 1]
      .map((ratio) => {
        const y = padTop + plotH * (1 - ratio);
        const tickVal = Math.round(maxCount * ratio);
        return `
          <line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${width - padRight}" y2="${y.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1"/>
          <text x="${padLeft - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="JetBrains Mono, monospace">${tickVal}</text>
        `;
      })
      .join("");

    const barsSvg = buckets
      .map((b, idx) => {
        const count = Number(b.count || 0);
        const barH = (count / maxCount) * plotH;
        const x = padLeft + idx * slotW + (slotW - barW) / 2;
        const y = padTop + (plotH - barH);
        const fillColor = count > 0 ? "var(--chart-bar)" : "var(--chart-bar-muted)";
        return `
          <g>
            <title>${escapeXml(b.range_label)}: ${count} project(s)</title>
            <rect class="chart-bar-rect" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, barH).toFixed(1)}" rx="2" fill="${fillColor}"/>
            <text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(12, y - 5).toFixed(1)}" text-anchor="middle" fill="var(--text-primary)" font-size="10.5" font-weight="500" font-family="JetBrains Mono, monospace">${count}</text>
            <text x="${(x + barW / 2).toFixed(1)}" y="${height - 12}" text-anchor="middle" fill="var(--text-secondary)" font-size="10" font-family="JetBrains Mono, monospace">${escapeXml(b.range_label)}</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="chart-legend" aria-hidden="true">
        <span class="legend-item"><span class="legend-swatch"></span>Reference Projects per Similarity Band</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Corpus similarity distribution histogram">
        ${gridLines}
        <line x1="${padLeft}" y1="${padTop + plotH}" x2="${width - padRight}" y2="${padTop + plotH}" stroke="var(--border)" stroke-width="1"/>
        ${barsSvg}
      </svg>
    `;
  }

  function renderHistoryTrendChart(container, items) {
    if (!items || items.length < 2) {
      renderEmptyChart(container, "At least 2 saved analyses are required to render a trend.");
      return;
    }

    // Chronological order (oldest -> newest, up to last 20 items)
    const series = [...items].slice(0, 20).reverse();
    const width = 760;
    const height = 185;
    const padLeft = 44;
    const padRight = 24;
    const padTop = 20;
    const padBottom = 30;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const points = series.map((item, idx) => {
      const x =
        series.length === 1
          ? padLeft + plotW / 2
          : padLeft + (idx / (series.length - 1)) * plotW;
      const val = Math.max(0, Math.min(100, Number(item.uniqueness_indicator || 0)));
      const y = padTop + plotH - (val / 100) * plotH;
      return { x, y, val, title: item.project_title };
    });

    const polylinePoints = points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const gridLines = [0, 25, 50, 75, 100]
      .map((tick) => {
        const y = padTop + plotH - (tick / 100) * plotH;
        return `
          <line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${width - padRight}" y2="${y.toFixed(1)}" stroke="var(--chart-grid)" stroke-width="1"/>
          <text x="${padLeft - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="JetBrains Mono, monospace">${tick}%</text>
        `;
      })
      .join("");

    const dots = points
      .map(
        (p, i) => `
        <g>
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="var(--chart-bar)" stroke="var(--chart-dot-stroke)" stroke-width="1.5">
            <title>${escapeXml(p.title)} (${p.val.toFixed(1)}%)</title>
          </circle>
          <text x="${p.x.toFixed(1)}" y="${height - 10}" text-anchor="middle" fill="var(--text-secondary)" font-size="9.5" font-family="JetBrains Mono, monospace">#${i + 1}</text>
        </g>
      `
      )
      .join("");

    container.innerHTML = `
      <div class="chart-legend" aria-hidden="true">
        <span class="legend-item"><span class="legend-swatch"></span>Uniqueness Indicator (%) — Chronological Runs</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Uniqueness indicator trend across recent analyses">
        ${gridLines}
        <polyline fill="none" stroke="var(--chart-bar)" stroke-width="2" points="${polylinePoints}"/>
        ${dots}
      </svg>
    `;
  }

  window.PredictorCharts = {
    renderTopMatchesChart,
    renderDistributionChart,
    renderHistoryTrendChart,
  };
})(window);
