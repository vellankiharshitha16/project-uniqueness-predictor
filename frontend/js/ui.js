/**
 * UI rendering helpers, safe HTML escaping, toasts, and confirmation modal.
 */
(function (window) {
  "use strict";

  const GEMINI_STATUS_LABELS = {
    connected: "Connected",
    success: "Connected",
    not_configured: "Not Configured",
    not_verified: "Configured (not verified)",
    overloaded: "Busy (overloaded)",
    quota_exceeded: "Quota / rate limit",
    invalid_api_key: "Invalid API key",
    model_not_found: "Model not found",
    server_error: "Server error",
    timeout: "Timed out",
    network_error: "Network error",
    invalid_response: "Invalid response",
    disabled: "Skipped",
  };

  const GEMINI_STATUS_HINTS = {
    overloaded: "Google's Gemini models are under high demand right now. Run the analysis again in a few minutes.",
    quota_exceeded: "The Gemini API quota or rate limit was reached. Wait a little and try again.",
    timeout: "Gemini took too long to respond. Try again shortly.",
    server_error: "Gemini returned a temporary server error. Try again shortly.",
    invalid_api_key: "The server's GEMINI_API_KEY was rejected. The administrator needs to update it.",
    model_not_found: "The configured Gemini models are unavailable. The administrator needs to update GEMINI_MODEL.",
    not_configured: "Gemini is not configured on this server.",
  };

  function geminiStatusLabel(g) {
    if (!g) return "--";
    if (g.connected) {
      return g.active_model && g.model && g.active_model !== g.model ? "Connected (fallback)" : "Connected";
    }
    return GEMINI_STATUS_LABELS[g.status] || String(g.status || "Error");
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDate(isoStr) {
    if (!isoStr) return "--";
    const date = new Date(isoStr);
    if (Number.isNaN(date.getTime())) return isoStr;
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function showToast(message, isError = false) {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast${isError ? " toast-error" : ""}`;
    toast.textContent = message;
    container.appendChild(toast);
    window.setTimeout(() => {
      toast.remove();
    }, 3600);
  }

  function confirmAction(title, message) {
    return new Promise((resolve) => {
      const modal = document.getElementById("confirm-modal");
      const titleEl = document.getElementById("modal-title");
      const msgEl = document.getElementById("modal-message");
      const cancelBtn = document.getElementById("modal-cancel-btn");
      const confirmBtn = document.getElementById("modal-confirm-btn");

      titleEl.textContent = title;
      msgEl.textContent = message;
      modal.classList.remove("hidden");
      confirmBtn.focus();

      function cleanup(result) {
        modal.classList.add("hidden");
        cancelBtn.removeEventListener("click", onCancel);
        confirmBtn.removeEventListener("click", onConfirm);
        modal.removeEventListener("click", onBackdrop);
        document.removeEventListener("keydown", onKeyDown);
        resolve(result);
      }

      function onCancel() {
        cleanup(false);
      }
      function onConfirm() {
        cleanup(true);
      }
      function onBackdrop(e) {
        if (e.target === modal) cleanup(false);
      }
      function onKeyDown(e) {
        if (e.key === "Escape") cleanup(false);
      }

      cancelBtn.addEventListener("click", onCancel);
      confirmBtn.addEventListener("click", onConfirm);
      modal.addEventListener("click", onBackdrop);
      document.addEventListener("keydown", onKeyDown);
    });
  }

  function getUniquenessBandLabel(score) {
    if (score >= 75) return "LOW CORPUS OVERLAP";
    if (score >= 45) return "MODERATE OVERLAP";
    return "HIGH CORPUS OVERLAP";
  }

  function renderAnalysisReport(report) {
    const emptyEl = document.getElementById("results-empty");
    const errBanner = document.getElementById("results-error-banner");
    const contentEl = document.getElementById("results-content");

    emptyEl.classList.add("hidden");
    if (errBanner) errBanner.classList.add("hidden");

    if (!report || !report.uniqueness || !report.statistics) {
      contentEl.classList.add("hidden");
      if (errBanner) {
        errBanner.classList.remove("hidden");
        document.getElementById("results-error-message").textContent =
          "The analysis payload was incomplete or malformed. Please submit the project again.";
      }
      return;
    }

    try {
      contentEl.classList.remove("hidden");

      const u = report.uniqueness;
      const stats = report.statistics;

      document.getElementById("result-meta-id").textContent =
        `REPORT ${String(report.analysis_id || "").slice(0, 8).toUpperCase()} · ${formatDate(report.created_at)}`;
      document.getElementById("results-heading").textContent = report.project_title || "Untitled Project";

    // A. Uniqueness Indicator
    const score = Number(u.uniqueness_indicator || 0);
    document.getElementById("res-uniqueness-score").textContent = `${score.toFixed(1)}%`;
    document.getElementById("res-uniqueness-band").textContent = getUniquenessBandLabel(score);
    document.getElementById("res-uniqueness-bar").style.width = `${Math.max(0, Math.min(100, score))}%`;
    document.getElementById("res-formula").textContent = u.calculation_formula;
    document.getElementById("res-uniqueness-explanation").textContent = u.explanation;
    document.getElementById("res-uniqueness-disclaimer").textContent = u.disclaimer;

    // Hybrid Metrics Breakdown (Keyword, Semantic, External, Overall)
    const hm = report.hybrid_metrics;
    const breakdownEl = document.getElementById("res-hybrid-breakdown");
    if (hm) {
      const rows = [
        { label: "Keyword Similarity (TF-IDF)", val: hm.keyword_similarity },
        { label: "Semantic Similarity", val: hm.semantic_similarity },
        { label: "External Research Relevance", val: hm.external_research_relevance },
        { label: "Overall Heuristic Ranking", val: hm.overall_heuristic_ranking },
      ];
      breakdownEl.innerHTML = rows
        .map((r) => {
          const hasVal = r.val !== null && r.val !== undefined;
          const pct = hasVal ? Math.max(0, Math.min(100, Number(r.val))) : 0;
          return `
            <div class="hybrid-metric-item">
              <div class="hybrid-metric-top">
                <span>${escapeHtml(r.label)}</span>
                <strong>${hasVal ? `${pct.toFixed(1)}%` : "N/A"}</strong>
              </div>
              <div class="mini-bar-track">
                <div class="mini-bar-fill" style="width: ${pct}%"></div>
              </div>
            </div>
          `;
        })
        .join("");
    } else {
      breakdownEl.innerHTML = "";
    }

    // Statistics
    const extPubs = report.external_publications || [];
    document.getElementById("stat-ref-count").textContent = String(stats.reference_projects_analyzed);
    document.getElementById("stat-related-label").textContent =
      `Related (>= ${stats.related_threshold_percentage}%)`;
    document.getElementById("stat-related-count").textContent = String(stats.potentially_related_projects);
    document.getElementById("stat-ext-count").textContent = String(extPubs.length);
    document.getElementById("stat-proc-time").textContent = `${Number(stats.processing_time_ms).toFixed(1)} ms`;

    const reqWrap = document.getElementById("res-research-query-wrap");
    const reqQueryEl = document.getElementById("res-research-query");
    if (report.research_query_used) {
      reqWrap.classList.remove("hidden");
      reqQueryEl.textContent = report.research_query_used;
    } else {
      reqWrap.classList.add("hidden");
    }

    const termsEl = document.getElementById("res-distinctive-terms");
    if (report.query_distinctive_terms && report.query_distinctive_terms.length > 0) {
      termsEl.innerHTML = report.query_distinctive_terms
        .map((t) => `<span class="chip">${escapeHtml(t)}</span>`)
        .join("");
    } else {
      termsEl.innerHTML = `<span class="muted-text">No distinctive terms extracted.</span>`;
    }

    // Charts
    window.PredictorCharts.renderTopMatchesChart(
      document.getElementById("chart-top-matches"),
      report.top_matches
    );
    window.PredictorCharts.renderDistributionChart(
      document.getElementById("chart-distribution"),
      report.similarity_distribution,
      stats.reference_projects_analyzed
    );

    // B. Local Dataset Matches (keep local student/reference records cleanly separated)
    const matchesEl = document.getElementById("res-matches-list");
    const localUnifiedById = new Map((report.local_matches || []).map((x) => [x.record_id, x]));
    if (!report.top_matches || report.top_matches.length === 0) {
      matchesEl.innerHTML = `
        <div class="empty-state">
          <h3>No Similar Local Reference Projects Found</h3>
          <p>The local reference corpus is either empty or contains no overlapping TF-IDF terms with your submission.</p>
        </div>
      `;
    } else {
      matchesEl.innerHTML = report.top_matches
        .map((m) => {
          const unified = localUnifiedById.get(m.project_id);
          const semVal = unified && unified.semantic_similarity !== undefined && unified.semantic_similarity !== null
            ? `<span class="chip">Semantic: ${Number(unified.semantic_similarity).toFixed(1)}%</span>`
            : "";
          const chips = (m.shared_terms || [])
            .map((t) => `<span class="chip">${escapeHtml(t)}</span>`)
            .join("");
          const labelTag = m.overlap_label
            ? `<span class="chip">Label: ${escapeHtml(m.overlap_label)}</span>`
            : "";
          return `
            <article class="match-item">
              <div class="match-top">
                <div>
                  <div class="match-id mono">${escapeHtml(m.project_id)} &middot; SOURCE: LOCAL DATASET</div>
                  <div class="match-title">${escapeHtml(m.project_title)}</div>
                </div>
                <div class="match-score-badge mono">${Number(m.similarity_percentage).toFixed(1)}% TF-IDF</div>
              </div>
              <p class="match-snippet">${escapeHtml(m.project_abstract_snippet)}</p>
              <div class="match-metrics-row">
                <div class="mini-bar-group">
                  <div class="mini-bar-label">
                    <span>Title Similarity</span>
                    <span class="mono">${Number(m.title_similarity_percentage).toFixed(1)}%</span>
                  </div>
                  <div class="mini-bar-track">
                    <div class="mini-bar-fill" style="width: ${Math.min(100, m.title_similarity_percentage)}%"></div>
                  </div>
                </div>
                <div class="mini-bar-group">
                  <div class="mini-bar-label">
                    <span>Abstract Similarity</span>
                    <span class="mono">${Number(m.abstract_similarity_percentage).toFixed(1)}%</span>
                  </div>
                  <div class="mini-bar-track">
                    <div class="mini-bar-fill" style="width: ${Math.min(100, m.abstract_similarity_percentage)}%"></div>
                  </div>
                </div>
              </div>
              <div class="match-explanation">${escapeHtml(m.overlap_explanation)}</div>
              <div class="chip-list">${semVal}${chips}${labelTag}</div>
            </article>
          `;
        })
        .join("");
    }

    // C. Semantic Matches
    renderSemanticMatches(report);

    // D. External Research Discovery
    renderExternalPublications(extPubs, report.methodology_statuses || []);

    // E. Analysis Methodology Statuses
    renderMethodologyStatuses(report.methodology_statuses || []);

    // F. Google Gemini 13-Section Qualitative Report
    renderGeminiReport(report.gemini_evaluation);

    // G. Automated Differentiation Recommendations
    const recEl = document.getElementById("res-recommendations-list");
    recEl.innerHTML = (report.recommendations || [])
      .map(
        (rec) => `
        <div class="rec-item">
          <div class="rec-cat">${escapeHtml(rec.category)}</div>
          <div class="rec-title">${escapeHtml(rec.title)}</div>
          <div class="rec-detail">${escapeHtml(rec.detail)}</div>
        </div>
      `
      )
      .join("");
    } catch (renderErr) {
      contentEl.classList.add("hidden");
      if (errBanner) {
        errBanner.classList.remove("hidden");
        document.getElementById("results-error-message").textContent =
          `Failed to render report: ${renderErr.message || "Unexpected rendering error."}`;
      }
    }
  }

  function renderGeminiReport(geminiEval) {
    const container = document.getElementById("res-gemini-report-body");
    const badge = document.getElementById("res-gemini-badge");
    if (!container || !badge) return;

    if (!geminiEval) {
      badge.textContent = "LEGACY REPORT";
      container.innerHTML = `
        <div class="clf-status-box">
          <p class="muted-text">This archived report was generated before Google Gemini evaluation was enabled.</p>
        </div>
      `;
      return;
    }

    badge.textContent = `${String(geminiEval.status || "unavailable").toUpperCase()} · ${geminiEval.model || "Gemini"}`;

    if (!geminiEval.available || !geminiEval.report) {
      container.innerHTML = `
        <div class="clf-status-box">
          <div class="clf-pred-header">
            <span class="clf-pred-label" style="font-size: 15px;">Gemini Qualitative Evaluation Unavailable</span>
            <span class="band-tag">${escapeHtml(String(geminiEval.status || "unavailable").toUpperCase())}</span>
          </div>
          <p class="muted-text">${escapeHtml(geminiEval.message || "Gemini report could not be generated.")}</p>
          ${GEMINI_STATUS_HINTS[geminiEval.status] ? `<p class="muted-text">${escapeHtml(GEMINI_STATUS_HINTS[geminiEval.status])}</p>` : ""}
          ${(geminiEval.attempted_models || []).length ? `<p class="muted-text" style="font-size: 12px;">Models attempted: ${escapeHtml(geminiEval.attempted_models.join(" → "))}</p>` : ""}
          <p class="muted-text" style="font-size: 12px; margin-top: 8px;">
            Measured TF-IDF, semantic similarity, and external research discovery sections above remain fully grounded and available.
          </p>
        </div>
      `;
      return;
    }

    const r = geminiEval.report;
    const textSections = [
      { title: "1. Executive Summary", text: r.executive_summary, full: true },
      { title: "2. Project Idea Understanding", text: r.project_idea_understanding },
      { title: "3. Overall Originality Assessment", text: r.overall_originality_assessment },
      { title: "4. Local Dataset Similarity Findings", text: r.local_dataset_similarity_findings },
      { title: "5. Semantic Similarity Findings", text: r.semantic_similarity_findings },
      { title: "6. Related Research Publications", text: r.related_research_publications },
      { title: "7. Research Gap Analysis", text: r.research_gap_analysis },
      { title: "8. Potentially Novel Aspects", text: r.potentially_novel_aspects, full: true },
    ];

    const listSections = [
      { title: "9. Strengths of the Proposed Project", items: r.strengths_of_proposed_project },
      { title: "10. Weaknesses and Limitations", items: r.weaknesses_and_limitations },
      { title: "11. Recommendations for Improving Uniqueness", items: r.recommendations_for_improving_uniqueness },
      { title: "12. Suggested Future Enhancements", items: r.suggested_future_enhancements },
    ];

    const textHtml = textSections
      .map(
        (s) => `
        <div class="gemini-section-card${s.full ? " span-full" : ""}">
          <div class="gemini-section-title">${escapeHtml(s.title)}</div>
          <div class="gemini-section-text">${escapeHtml(s.text)}</div>
        </div>
      `
      )
      .join("");

    const listHtml = listSections
      .map(
        (s) => `
        <div class="gemini-section-card">
          <div class="gemini-section-title">${escapeHtml(s.title)}</div>
          <ul class="gemini-list">
            ${(s.items || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}
          </ul>
        </div>
      `
      )
      .join("");

    const conclusionHtml = `
      <div class="gemini-section-card span-full">
        <div class="gemini-section-title">13. Final Conclusion</div>
        <div class="gemini-section-text">${escapeHtml(r.final_conclusion)}</div>
      </div>
    `;

    container.innerHTML = `
      <div class="notice-banner" style="margin-bottom: 14px;">
        <strong>Evidence-Grounded Synthesis (${escapeHtml(geminiEval.model)} · ${Number(geminiEval.latency_ms || 0).toFixed(0)} ms):</strong>
        Qualitative commentary generated from retrieved matches and measured scores. Not a substitute for peer review.
        ${geminiEval.fallback_used ? `<br><span style="font-size: 12px;">Fallback model used (attempted: ${escapeHtml((geminiEval.attempted_models || []).join(" → "))}).</span>` : ""}
      </div>
      <div class="gemini-report-grid">
        ${textHtml}
        ${listHtml}
        ${conclusionHtml}
      </div>
    `;
  }

  function renderDashboardStatusGrid(container, hybrid) {
    if (!container) return;
    if (!hybrid) {
      container.innerHTML = `
        <div class="method-card">
          <div class="method-card-top">
            <span class="method-name">Backend API</span>
            <span class="band-tag">UNREACHABLE</span>
          </div>
          <div class="method-detail">Unable to load live component status.</div>
        </div>
      `;
      return;
    }

    const g = hybrid.gemini || {};
    const sem = hybrid.semantic || {};
    const ext = hybrid.external_research || {};
    const latest = hybrid.latest_analysis;

    const cards = [
      {
        name: "Gemini API Connection",
        status: geminiStatusLabel(g).toUpperCase(),
        detail: `${g.active_model || g.model || "No model"} — ${g.message || ""}`,
      },
      {
        name: "Semantic Model",
        status: String(sem.state || "not_loaded").toUpperCase(),
        detail: `${sem.model_name || "all-MiniLM-L6-v2"} (${sem.cached_embeddings_count || 0} cached)`,
      },
      {
        name: "Reference Dataset",
        status: `${hybrid.local_dataset_records || 0} RECORDS`,
        detail: `Version ${hybrid.dataset_version || "v0"} · No classifier training required`,
      },
      {
        name: "OpenAlex / Crossref / arXiv",
        status: ext.enabled ? "ENABLED" : "DISABLED",
        detail: `${ext.stored_publications_count || 0} cached publications · ${ext.timeout_seconds || 8}s timeout`,
      },
      {
        name: "Latest Analysis",
        status: latest ? `${Number(latest.uniqueness_indicator).toFixed(1)}% UNIQ` : "NONE YET",
        detail: latest ? `${latest.project_title} (${formatDate(latest.created_at)})` : "Submit a project to generate your first report.",
      },
    ];

    container.innerHTML = cards
      .map(
        (c) => `
        <div class="method-card">
          <div class="method-card-top">
            <span class="method-name">${escapeHtml(c.name)}</span>
            <span class="band-tag">${escapeHtml(c.status)}</span>
          </div>
          <div class="method-detail">${escapeHtml(c.detail)}</div>
        </div>
      `
      )
      .join("");
  }

  function renderHistoryTable(container, items, onView, onDelete) {
    if (!items || items.length === 0) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>No Analysis Records Found</h3>
          <p>Run a project analysis or clear your active search filters.</p>
        </div>
      `;
      return;
    }

    const rowsHtml = items
      .map((item) => {
        const modeText = escapeHtml(
          item.analysis_mode === "hybrid_gemini"
            ? "Hybrid + Gemini"
            : item.analysis_mode === "hybrid"
              ? "Hybrid"
              : "Local TF-IDF"
        );
        return `
          <tr>
            <td>
              <div style="font-weight: 500; color: var(--text-primary);">${escapeHtml(item.project_title)}</div>
              <div class="mono" style="font-size: 11px; color: var(--text-muted);">${escapeHtml(item.analysis_id.slice(0, 8))} &middot; ${item.reference_count} refs</div>
            </td>
            <td class="mono" style="font-size: 12px;">${escapeHtml(formatDate(item.created_at))}</td>
            <td class="mono">${Number(item.uniqueness_indicator).toFixed(1)}%</td>
            <td class="mono">${Number(item.highest_similarity_percentage).toFixed(1)}%</td>
            <td><span class="chip">${modeText}</span></td>
            <td>
              <div class="table-actions">
                <button class="btn btn-sm btn-secondary js-view-history" data-id="${escapeHtml(item.analysis_id)}" type="button">View Report</button>
                <button class="btn btn-sm btn-ghost js-del-history" data-id="${escapeHtml(item.analysis_id)}" data-title="${escapeHtml(item.project_title)}" type="button">Delete</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Project Title</th>
              <th>Analysis Date</th>
              <th>Uniqueness</th>
              <th>Max Similarity</th>
              <th>Mode</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    container.querySelectorAll(".js-view-history").forEach((btn) => {
      btn.addEventListener("click", () => onView(btn.dataset.id));
    });
    container.querySelectorAll(".js-del-history").forEach((btn) => {
      btn.addEventListener("click", () => onDelete(btn.dataset.id, btn.dataset.title));
    });
  }

  function renderModelStatusPanel(container, statusData) {
    if (!statusData.trained) {
      container.innerHTML = `
        <div class="clf-status-box">
          <div class="clf-pred-header">
            <span class="clf-pred-label" style="font-size: 15px;">Not Trained</span>
            <span class="band-tag">INACTIVE</span>
          </div>
          <p class="muted-text">${escapeHtml(statusData.message)}</p>
          <p class="muted-text" style="font-size: 12px; margin-top: 8px;">${escapeHtml(statusData.instructions || "")}</p>
        </div>
      `;
      return;
    }

    const m = statusData.metrics || {};
    const distEntries = Object.entries(statusData.class_distribution || {})
      .map(([k, v]) => `<span class="chip">${escapeHtml(k)}: ${v}</span>`)
      .join("");

    container.innerHTML = `
      <div class="clf-status-box">
        <div class="clf-pred-header">
          <div>
            <div class="sub-label" style="margin-bottom:2px;">Active Model</div>
            <div class="clf-pred-label" style="font-size: 15px;">${escapeHtml(statusData.algorithm)}</div>
          </div>
          <span class="band-tag">ACTIVE</span>
        </div>
        <div class="stats-grid" style="margin-top: 10px;">
          <div class="stat-tile">
            <span class="stat-label">Test Accuracy</span>
            <span class="stat-value mono" style="font-size:16px;">${((m.accuracy || 0) * 100).toFixed(1)}%</span>
          </div>
          <div class="stat-tile">
            <span class="stat-label">Macro F1</span>
            <span class="stat-value mono" style="font-size:16px;">${((m.macro_f1 || 0) * 100).toFixed(1)}%</span>
          </div>
          <div class="stat-tile">
            <span class="stat-label">Train / Test Split</span>
            <span class="stat-value mono" style="font-size:16px;">${m.train_samples || 0} / ${m.test_samples || 0}</span>
          </div>
          <div class="stat-tile">
            <span class="stat-label">Last Trained</span>
            <span class="stat-value mono" style="font-size:12px;">${escapeHtml(formatDate(statusData.trained_at))}</span>
          </div>
        </div>
        <div class="distinctive-terms-wrap">
          <span class="sub-label">Class Distribution</span>
          <div class="chip-list">${distEntries}</div>
        </div>
      </div>
    `;
  }

  function renderDatasetUploadResult(container, res, isDryRun) {
    container.classList.remove("hidden");
    const warningsHtml =
      res.validation_warnings && res.validation_warnings.length > 0
        ? `<ul class="warning-list">${res.validation_warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`
        : "";

    const previewRows = (res.preview || [])
      .slice(0, 10)
      .map(
        (row) => `
        <tr>
          <td class="mono">${escapeHtml(row.project_id)}</td>
          <td>${escapeHtml(row.project_title)}</td>
          <td>${row.overlap_label ? `<span class="chip">${escapeHtml(row.overlap_label)}</span>` : `<span class="muted-text">--</span>`}</td>
          <td class="mono">${escapeHtml(row.status)}</td>
        </tr>
      `
      )
      .join("");

    container.innerHTML = `
      <div class="sub-label">${isDryRun ? "Validation Preview" : "Import Summary"} &middot; ${escapeHtml(res.filename)}</div>
      <div class="chip-list" style="margin-bottom: 10px;">
        <span class="chip">Rows: ${res.total_rows_in_file}</span>
        <span class="chip">Valid: ${res.valid_rows}</span>
        <span class="chip">Inserted: ${res.inserted_rows}</span>
        <span class="chip">Updated: ${res.updated_rows}</span>
        <span class="chip">Skipped: ${res.skipped_invalid_rows}</span>
        <span class="chip">Labeled: ${res.labeled_rows_in_file}</span>
      </div>
      ${warningsHtml}
      <div class="table-scroll" style="margin-top: 10px;">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Title</th>
              <th>Label</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>${previewRows}</tbody>
        </table>
      </div>
    `;
  }

  function renderDatasetRecordsTable(container, records, onEdit, onDelete) {
    if (!records || records.length === 0) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>No Reference Records Stored</h3>
          <p>Upload a CSV file or add individual reference project records above.</p>
        </div>
      `;
      return;
    }

    const rowsHtml = records
      .map(
        (rec) => `
        <tr>
          <td class="mono">${escapeHtml(rec.project_id)}</td>
          <td>
            <div style="font-weight: 500; color: var(--text-primary);">${escapeHtml(rec.project_title)}</div>
            <div class="muted-text" style="font-size: 12px;">${escapeHtml(rec.project_abstract.slice(0, 110))}${rec.project_abstract.length > 110 ? "..." : ""}</div>
          </td>
          <td class="mono" style="font-size: 11.5px;">${escapeHtml(rec.source)}</td>
          <td>
            <div class="table-actions">
              <button class="btn btn-sm btn-secondary js-edit-record" data-id="${escapeHtml(rec.project_id)}" type="button">Edit</button>
              <button class="btn btn-sm btn-ghost js-del-record" data-id="${escapeHtml(rec.project_id)}" type="button">Remove</button>
            </div>
          </td>
        </tr>
      `
      )
      .join("");

    container.innerHTML = `
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Project ID</th>
              <th>Title &amp; Abstract</th>
              <th>Source</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    const recordMap = new Map(records.map((r) => [r.project_id, r]));
    container.querySelectorAll(".js-edit-record").forEach((btn) => {
      btn.addEventListener("click", () => onEdit(recordMap.get(btn.dataset.id)));
    });
    container.querySelectorAll(".js-del-record").forEach((btn) => {
      btn.addEventListener("click", () => onDelete(btn.dataset.id));
    });
  }

  function renderSemanticMatches(report) {
    const container = document.getElementById("res-semantic-list");
    const badge = document.getElementById("res-semantic-badge");
    const semMatches = report.semantic_matches || [];
    const semMethod = (report.methodology_statuses || []).find(
      (s) => s.component === "Semantic Embeddings"
    );

    if (semMethod) {
      badge.textContent = semMethod.status.toUpperCase();
    } else {
      badge.textContent = "EMBEDDINGS";
    }

    if (semMethod && (semMethod.status === "disabled" || semMethod.status === "unavailable")) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>Semantic Embeddings ${semMethod.status === "disabled" ? "Skipped" : "Unavailable"}</h3>
          <p>${escapeHtml(semMethod.detail)}</p>
        </div>
      `;
      return;
    }

    if (!semMatches.length) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>No High Semantic Matches Found</h3>
          <p>No local projects or external publications crossed the semantic similarity threshold.</p>
        </div>
      `;
      return;
    }

    container.innerHTML = semMatches
      .map((item) => {
        const typeLabel = item.source_type === "publication" ? "PUBLICATION" : "LOCAL PROJECT";
        const urlLink = item.url
          ? `<a class="source-link" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">Open Source &nearr;</a>`
          : "";
        return `
          <article class="match-item">
            <div class="match-top">
              <div>
                <div class="match-id mono">${escapeHtml(typeLabel)} &middot; ${escapeHtml(item.source_name)}</div>
                <div class="match-title">${escapeHtml(item.title)}</div>
              </div>
              <div class="match-score-badge mono">${Number(item.semantic_similarity || 0).toFixed(1)}% Semantic</div>
            </div>
            ${item.abstract ? `<p class="match-snippet">${escapeHtml(item.abstract)}</p>` : ""}
            <div class="match-explanation">${escapeHtml(item.explanation)}</div>
            <div class="chip-list">
              ${item.tfidf_similarity !== undefined && item.tfidf_similarity !== null ? `<span class="chip">TF-IDF: ${Number(item.tfidf_similarity).toFixed(1)}%</span>` : ""}
              ${item.doi ? `<span class="chip">DOI: ${escapeHtml(item.doi)}</span>` : ""}
              ${urlLink}
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderExternalPublications(publications, methodologyStatuses) {
    const container = document.getElementById("res-external-list");
    const extStatuses = (methodologyStatuses || []).filter((s) =>
      ["OpenAlex", "Crossref", "arXiv"].includes(s.component)
    );

    if (!publications || publications.length === 0) {
      const allDisabled =
        extStatuses.length > 0 && extStatuses.every((s) => s.status === "disabled");
      const statusSummary = extStatuses
        .map((s) => `${s.component}: ${s.status}`)
        .join(" · ");
      container.innerHTML = `
        <div class="empty-state">
          <h3>${allDisabled ? "External Scholarly Discovery Disabled" : "No External Publications Retrieved"}</h3>
          <p>${escapeHtml(
            allDisabled
              ? "External API search was unchecked for this submission. Local TF-IDF and semantic checks remain active."
              : statusSummary || "External providers returned no matching publications for this query."
          )}</p>
        </div>
      `;
      return;
    }

    container.innerHTML = publications
      .map((pub) => {
        const authorsText =
          pub.authors && pub.authors.length > 0
            ? pub.authors.slice(0, 4).join(", ") + (pub.authors.length > 4 ? " et al." : "")
            : "Authors not listed";
        const yearText = pub.publication_year ? String(pub.publication_year) : "Year N/A";
        const alsoText =
          pub.also_indexed_in && pub.also_indexed_in.length > 0
            ? `<span class="chip">Also indexed in: ${escapeHtml(pub.also_indexed_in.join(", "))}</span>`
            : "";
        const doiChip = pub.doi ? `<span class="chip">DOI: ${escapeHtml(pub.doi)}</span>` : "";
        const relScore =
          pub.combined_ranking_score !== undefined && pub.combined_ranking_score !== null
            ? `${Number(pub.combined_ranking_score).toFixed(1)}% Rank`
            : "Indexed";
        const linkHtml = pub.url
          ? `<a class="source-link" href="${escapeHtml(pub.url)}" target="_blank" rel="noopener noreferrer">View Publication (${escapeHtml(pub.source_name)}) &nearr;</a>`
          : "";
        const snippet = pub.abstract
          ? (pub.abstract.length > 260 ? `${pub.abstract.slice(0, 257)}...` : pub.abstract)
          : "Abstract text was not supplied by this provider.";

        return `
          <article class="match-item">
            <div class="match-top">
              <div>
                <div class="match-id mono">SCHOLARLY PUBLICATION &middot; ${escapeHtml(pub.source_name.toUpperCase())}</div>
                <div class="match-title">${escapeHtml(pub.title)}</div>
              </div>
              <div class="match-score-badge mono">${escapeHtml(relScore)}</div>
            </div>
            <div class="pub-meta-row">
              <span><strong>Authors:</strong> ${escapeHtml(authorsText)}</span>
              <span class="mono"><strong>Year:</strong> ${escapeHtml(yearText)}</span>
            </div>
            <p class="match-snippet">${escapeHtml(snippet)}</p>
            <div class="match-explanation">${escapeHtml(pub.explanation)}</div>
            <div class="chip-list" style="align-items: center;">
              ${pub.semantic_similarity !== undefined && pub.semantic_similarity !== null ? `<span class="chip">Semantic: ${Number(pub.semantic_similarity).toFixed(1)}%</span>` : ""}
              ${pub.tfidf_similarity !== undefined && pub.tfidf_similarity !== null ? `<span class="chip">Keyword: ${Number(pub.tfidf_similarity).toFixed(1)}%</span>` : ""}
              ${doiChip}
              ${alsoText}
              ${linkHtml}
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderMethodologyStatuses(statuses) {
    const grid = document.getElementById("res-methodology-grid");
    if (!statuses || statuses.length === 0) {
      grid.innerHTML = `<div class="muted-text">Methodology metadata unavailable for this legacy report.</div>`;
      return;
    }

    grid.innerHTML = statuses
      .map(
        (s) => `
        <div class="method-card">
          <div class="method-card-top">
            <span class="method-name">${escapeHtml(s.component)}</span>
            <span class="band-tag">${escapeHtml(String(s.status).toUpperCase())}</span>
          </div>
          <div class="method-detail">${escapeHtml(s.detail)}</div>
        </div>
      `
      )
      .join("");
  }

  window.PredictorUI = {
    escapeHtml,
    geminiStatusLabel,
    formatDate,
    showToast,
    confirmAction,
    renderAnalysisReport,
    renderDashboardStatusGrid,
    renderExternalPublications,
    renderMethodologyStatuses,
    renderHistoryTable,
    renderModelStatusPanel,
    renderDatasetUploadResult,
    renderDatasetRecordsTable,
  };
})(window);
