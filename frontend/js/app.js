/**
 * Main SPA controller for Project Uniqueness Predictor (Obsidian Research Console).
 */
(function (window, document) {
  "use strict";

  const THEME_STORAGE_KEY = "pup_theme";

  const VIEW_TITLES = {
    landing: "Overview",
    analyze: "Analyze Project",
    results: "Analysis Report",
    history: "Analysis History",
    dataset: "Dataset & Model",
  };

  const state = {
    currentView: "landing",
    currentReport: null,
    selectedCsvFile: null,
    datasetEligibleForTraining: false,
    theme: "night",
  };

  function getStoredTheme() {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "day" || saved === "night") return saved;
    } catch (_err) {
      // Ignore storage access errors in restricted contexts
    }
    const attr = document.documentElement.getAttribute("data-theme");
    return attr === "day" ? "day" : "night";
  }

  function applyTheme(theme, animate = false) {
    const validTheme = theme === "day" ? "day" : "night";
    state.theme = validTheme;

    if (animate) {
      document.documentElement.classList.add("theme-transitioning");
      window.setTimeout(() => {
        document.documentElement.classList.remove("theme-transitioning");
      }, 280);
    }

    document.documentElement.setAttribute("data-theme", validTheme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, validTheme);
    } catch (_err) {
      // Ignore storage quota/privacy errors
    }

    const toggleBtn = document.getElementById("theme-toggle-btn");
    const toggleLabel = document.getElementById("theme-toggle-label");
    if (toggleBtn && toggleLabel) {
      const isNight = validTheme === "night";
      toggleBtn.setAttribute("aria-checked", isNight ? "true" : "false");
      toggleBtn.setAttribute(
        "aria-label",
        isNight ? "Night theme active. Switch to Day theme" : "Day theme active. Switch to Night theme"
      );
      toggleBtn.title = isNight ? "Switch to Warm Porcelain (Day)" : "Switch to Midnight Graphite (Night)";
      toggleLabel.textContent = isNight ? "Night" : "Day";
    }
  }

  function toggleTheme() {
    applyTheme(state.theme === "night" ? "day" : "night", true);
  }

  function countWords(text) {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }

  function closeMobileSidebar() {
    document.getElementById("sidebar").classList.remove("open");
    document.getElementById("sidebar-backdrop").classList.add("hidden");
  }

  function openMobileSidebar() {
    document.getElementById("sidebar").classList.add("open");
    document.getElementById("sidebar-backdrop").classList.remove("hidden");
  }

  function navigateTo(viewName) {
    if (!VIEW_TITLES[viewName]) viewName = "landing";
    state.currentView = viewName;

    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("active", el.id === `view-${viewName}`);
    });

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === viewName);
    });

    document.getElementById("topbar-view-title").textContent = VIEW_TITLES[viewName];
    closeMobileSidebar();

    if (viewName === "history") {
      loadHistory();
    } else if (viewName === "dataset") {
      loadDatasetView();
    }
  }

  async function refreshTelemetry(verifyGemini = false) {
    try {
      const [health, hybrid] = await Promise.all([
        window.PredictorAPI.getHealth(),
        window.PredictorAPI.getHybridStatus(verifyGemini).catch(() => null),
      ]);
      document.getElementById("sidebar-api-status").textContent =
        health.database_connected ? "Online" : "Degraded";
      document.getElementById("sidebar-corpus-count").textContent =
        `${health.reference_projects_count} docs`;

      const geminiEl = document.getElementById("sidebar-gemini-status");
      if (geminiEl) {
        if (hybrid && hybrid.gemini) {
          geminiEl.textContent = window.PredictorUI.geminiStatusLabel(hybrid.gemini);
        } else {
          geminiEl.textContent = health.gemini_configured ? "Configured" : "Not Configured";
        }
      }

      const semEl = document.getElementById("sidebar-semantic-status");
      if (semEl && hybrid && hybrid.semantic) {
        const st = hybrid.semantic.state;
        const map = {
          ready: "Ready",
          not_loaded: "Lazy Ready",
          loading: "Loading",
          unavailable: "Unavailable",
          disabled: "Disabled",
        };
        semEl.textContent = map[st] || st;
      }

      window.PredictorUI.renderDashboardStatusGrid(
        document.getElementById("dashboard-status-grid"),
        hybrid
      );
    } catch (_err) {
      document.getElementById("sidebar-api-status").textContent = "Offline";
      document.getElementById("sidebar-corpus-count").textContent = "--";
      const geminiEl = document.getElementById("sidebar-gemini-status");
      if (geminiEl) geminiEl.textContent = "--";
      const semEl = document.getElementById("sidebar-semantic-status");
      if (semEl) semEl.textContent = "--";
      window.PredictorUI.renderDashboardStatusGrid(
        document.getElementById("dashboard-status-grid"),
        null
      );
    }
  }

  function updateFormCounters() {
    const titleInput = document.getElementById("input-title");
    const abstractInput = document.getElementById("input-abstract");

    const titleVal = titleInput.value;
    const abstractVal = abstractInput.value;

    document.getElementById("title-counter").textContent =
      `${titleVal.length} / 300 chars · ${countWords(titleVal)} words`;
    document.getElementById("abstract-counter").textContent =
      `${abstractVal.length} / 10000 chars · ${countWords(abstractVal)} words`;
  }

  function validateAnalyzeForm() {
    const title = document.getElementById("input-title").value.trim();
    const abstract = document.getElementById("input-abstract").value.trim();
    const titleErr = document.getElementById("title-error");
    const abstractErr = document.getElementById("abstract-error");

    titleErr.textContent = "";
    abstractErr.textContent = "";

    let valid = true;
    if (title.length < 5) {
      titleErr.textContent = "Project title must be at least 5 characters.";
      valid = false;
    }
    if (abstract.length < 20 || countWords(abstract) < 5) {
      abstractErr.textContent = "Project abstract must be at least 20 characters and 5 words.";
      valid = false;
    }
    return valid;
  }

  async function handleAnalyzeSubmit(event) {
    event.preventDefault();
    if (!validateAnalyzeForm()) return;

    const title = document.getElementById("input-title").value.trim();
    const abstract = document.getElementById("input-abstract").value.trim();
    const includeSemantic = document.getElementById("opt-include-semantic")?.checked !== false;
    const includeExternalResearch = document.getElementById("opt-include-external")?.checked !== false;
    const includeGemini = document.getElementById("opt-include-gemini")?.checked !== false;
    const submitBtn = document.getElementById("analyze-submit-btn");
    const loadingEl = document.getElementById("analyze-loading");

    submitBtn.disabled = true;
    loadingEl.classList.remove("hidden");

    try {
      const report = await window.PredictorAPI.analyzeProject(title, abstract, {
        includeSemantic,
        includeExternalResearch,
        includeGemini,
      });
      state.currentReport = report;
      window.PredictorUI.renderAnalysisReport(report);
      await refreshTelemetry(false);
      navigateTo("results");
      window.PredictorUI.showToast("Analysis report generated and saved to history.");
    } catch (err) {
      window.PredictorUI.showToast(err.message || "Analysis failed.", true);
    } finally {
      submitBtn.disabled = false;
      loadingEl.classList.add("hidden");
    }
  }

  function buildMarkdownReport(report) {
    const lines = [
      `# Project Uniqueness Predictor — Analytical Report`,
      ``,
      `- **Analysis ID:** ${report.analysis_id}`,
      `- **Date:** ${report.created_at}`,
      `- **Project Title:** ${report.project_title}`,
      ``,
      `## Uniqueness Indicator (Heuristic)`,
      `- **Uniqueness Indicator:** ${report.uniqueness.uniqueness_indicator}%`,
      `- **Highest Similarity:** ${report.uniqueness.highest_similarity_percentage}%`,
      `- **Calculation:** ${report.uniqueness.calculation_formula}`,
      `- **Note:** ${report.uniqueness.disclaimer}`,
      ``,
      `## Analysis Statistics`,
      `- Reference Projects Analyzed: ${report.statistics.reference_projects_analyzed}`,
      `- Potentially Related Projects (>= ${report.statistics.related_threshold_percentage}%): ${report.statistics.potentially_related_projects}`,
      `- Processing Time: ${report.statistics.processing_time_ms} ms`,
      ``,
      `## Top Matching Projects`,
    ];

    if (!report.top_matches || report.top_matches.length === 0) {
      lines.push(`No matching reference projects detected.`);
    } else {
      report.top_matches.forEach((m, i) => {
        lines.push(
          `${i + 1}. **${m.project_title}** (${m.project_id}) — Combined: ${m.similarity_percentage}% (Title: ${m.title_similarity_percentage}%, Abstract: ${m.abstract_similarity_percentage}%)`
        );
        lines.push(`   - Shared Terms: ${(m.shared_terms || []).join(", ") || "None"}`);
        lines.push(`   - Detail: ${m.overlap_explanation}`);
      });
    }

    lines.push(``, `## Google Gemini Qualitative Evaluation`);
    if (report.gemini_evaluation && report.gemini_evaluation.available && report.gemini_evaluation.report) {
      const g = report.gemini_evaluation.report;
      lines.push(`- Model: ${report.gemini_evaluation.model}`);
      if (report.gemini_evaluation.fallback_used) {
        lines.push(`- Fallback used (attempted: ${(report.gemini_evaluation.attempted_models || []).join(" -> ")})`);
      }
      lines.push(``, `### 1. Executive Summary`, g.executive_summary);
      lines.push(``, `### 2. Project Idea Understanding`, g.project_idea_understanding);
      lines.push(``, `### 3. Overall Originality Assessment`, g.overall_originality_assessment);
      lines.push(``, `### 4. Local Dataset Similarity Findings`, g.local_dataset_similarity_findings);
      lines.push(``, `### 5. Semantic Similarity Findings`, g.semantic_similarity_findings);
      lines.push(``, `### 6. Related Research Publications`, g.related_research_publications);
      lines.push(``, `### 7. Research Gap Analysis`, g.research_gap_analysis);
      lines.push(``, `### 8. Potentially Novel Aspects`, g.potentially_novel_aspects);
      lines.push(``, `### 9. Strengths`, ...g.strengths_of_proposed_project.map((x) => `- ${x}`));
      lines.push(``, `### 10. Weaknesses & Limitations`, ...g.weaknesses_and_limitations.map((x) => `- ${x}`));
      lines.push(``, `### 11. Recommendations for Improving Uniqueness`, ...g.recommendations_for_improving_uniqueness.map((x) => `- ${x}`));
      lines.push(``, `### 12. Suggested Future Enhancements`, ...g.suggested_future_enhancements.map((x) => `- ${x}`));
      lines.push(``, `### 13. Final Conclusion`, g.final_conclusion);
    } else {
      lines.push(`- Status: ${report.gemini_evaluation?.status || "unavailable"}`);
      lines.push(`- Note: ${report.gemini_evaluation?.message || "No Gemini report generated."}`);
      if ((report.gemini_evaluation?.attempted_models || []).length) {
        lines.push(`- Models attempted: ${report.gemini_evaluation.attempted_models.join(" -> ")}`);
      }
    }

    lines.push(``, `## Recommendations`);
    (report.recommendations || []).forEach((rec) => {
      lines.push(`- **${rec.title} (${rec.category}):** ${rec.detail}`);
    });

    return lines.join("\n");
  }

  function downloadFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportReportCsv(report) {
    const csvEscape = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const headers = [
      "analysis_id",
      "submitted_title",
      "uniqueness_indicator",
      "match_project_id",
      "match_project_title",
      "combined_similarity_pct",
      "title_similarity_pct",
      "abstract_similarity_pct",
      "shared_terms",
    ];
    const rows =
      report.top_matches && report.top_matches.length > 0
        ? report.top_matches.map((m) => [
            report.analysis_id,
            report.project_title,
            report.uniqueness.uniqueness_indicator,
            m.project_id,
            m.project_title,
            m.similarity_percentage,
            m.title_similarity_percentage,
            m.abstract_similarity_percentage,
            (m.shared_terms || []).join("; "),
          ])
        : [[report.analysis_id, report.project_title, report.uniqueness.uniqueness_indicator, "", "", 0, 0, 0, ""]];

    const csvContent = [headers, ...rows].map((r) => r.map(csvEscape).join(",")).join("\n");
    downloadFile(`uniqueness_report_${report.analysis_id.slice(0, 8)}.csv`, csvContent, "text/csv;charset=utf-8");
  }

  async function loadHistory() {
    const search = document.getElementById("history-search").value;
    const uniquenessBand = document.getElementById("history-filter").value;
    const tableWrap = document.getElementById("history-table-wrap");
    const trendCard = document.getElementById("history-trend-card");

    try {
      const data = await window.PredictorAPI.getHistory({ search, uniquenessBand });
      if (data.items && data.items.length >= 2) {
        trendCard.classList.remove("hidden");
        window.PredictorCharts.renderHistoryTrendChart(
          document.getElementById("chart-history-trend"),
          data.items
        );
      } else {
        trendCard.classList.add("hidden");
      }

      window.PredictorUI.renderHistoryTable(
        tableWrap,
        data.items,
        async (analysisId) => {
          try {
            const report = await window.PredictorAPI.getHistoryReport(analysisId);
            state.currentReport = report;
            window.PredictorUI.renderAnalysisReport(report);
            navigateTo("results");
          } catch (err) {
            window.PredictorUI.showToast(err.message, true);
          }
        },
        async (analysisId, title) => {
          const confirmed = await window.PredictorUI.confirmAction(
            "Delete Analysis Record",
            `Permanently remove "${title}" from analysis history?`
          );
          if (!confirmed) return;
          try {
            await window.PredictorAPI.deleteHistoryItem(analysisId);
            window.PredictorUI.showToast("Analysis record deleted.");
            loadHistory();
          } catch (err) {
            window.PredictorUI.showToast(err.message, true);
          }
        }
      );
    } catch (err) {
      tableWrap.innerHTML = `<div class="empty-state"><p>${window.PredictorUI.escapeHtml(err.message)}</p></div>`;
    }
  }

  function openEditRecordModal(rec) {
    if (!rec) return;
    document.getElementById("edit-rec-id").value = rec.project_id;
    document.getElementById("edit-rec-title").value = rec.project_title;
    document.getElementById("edit-rec-abstract").value = rec.project_abstract;
    document.getElementById("edit-record-modal").classList.remove("hidden");
  }

  function closeEditRecordModal() {
    document.getElementById("edit-record-modal").classList.add("hidden");
  }

  async function loadDatasetView() {
    try {
      const search = document.getElementById("dataset-search").value;
      const [stats, recordsRes] = await Promise.all([
        window.PredictorAPI.getDatasetStats(),
        window.PredictorAPI.getDatasetRecords(search),
      ]);

      document.getElementById("ds-total").textContent = String(stats.total_records);
      document.getElementById("ds-version").textContent = stats.dataset_version || "v0";
      document.getElementById("ds-avg-words").textContent = String(stats.average_abstract_words ?? 0);
      document.getElementById("ds-duplicates").textContent = String(stats.duplicate_content_groups);
      document.getElementById("ds-avg-title").textContent = String(stats.average_title_words ?? 0);
      document.getElementById("ds-last-updated").textContent = window.PredictorUI.formatDate(stats.last_updated_at);

      window.PredictorUI.renderDatasetRecordsTable(
        document.getElementById("dataset-records-table"),
        recordsRes.records,
        (rec) => openEditRecordModal(rec),
        async (projectId) => {
          const confirmed = await window.PredictorUI.confirmAction(
            "Remove Reference Record",
            `Remove reference project "${projectId}" from the stored corpus?`
          );
          if (!confirmed) return;
          try {
            await window.PredictorAPI.deleteDatasetRecord(projectId);
            window.PredictorUI.showToast(`Removed ${projectId}.`);
            await refreshTelemetry(false);
            loadDatasetView();
          } catch (err) {
            window.PredictorUI.showToast(err.message, true);
          }
        }
      );
    } catch (err) {
      window.PredictorUI.showToast(err.message, true);
    }
  }

  function handleSelectedCsvFile(file) {
    if (!file) return;
    state.selectedCsvFile = file;
    document.getElementById("csv-selected-name").textContent =
      `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    document.getElementById("btn-preview-csv").disabled = false;
    document.getElementById("btn-import-csv").disabled = false;
  }

  async function runCsvUpload(dryRun) {
    if (!state.selectedCsvFile) return;
    const previewBtn = document.getElementById("btn-preview-csv");
    const importBtn = document.getElementById("btn-import-csv");
    previewBtn.disabled = true;
    importBtn.disabled = true;

    try {
      const res = await window.PredictorAPI.uploadDataset(state.selectedCsvFile, dryRun);
      window.PredictorUI.renderDatasetUploadResult(
        document.getElementById("csv-upload-result"),
        res,
        dryRun
      );
      window.PredictorUI.showToast(
        dryRun
          ? `CSV validated: ${res.valid_rows} valid row(s).`
          : `Imported ${res.inserted_rows} new and ${res.updated_rows} updated record(s).`
      );
      if (!dryRun) {
        await refreshTelemetry();
        await loadDatasetView();
      }
    } catch (err) {
      window.PredictorUI.showToast(err.message, true);
    } finally {
      previewBtn.disabled = false;
      importBtn.disabled = false;
    }
  }

  function bindEvents() {
    // Navigation buttons (delegated so dynamic buttons inside rendered sections also work)
    document.addEventListener("click", (event) => {
      const target = event.target.closest("[data-nav]");
      if (!target) return;
      event.preventDefault();
      navigateTo(target.dataset.nav);
    });

    // Mobile sidebar controls
    document.getElementById("sidebar-open-btn").addEventListener("click", openMobileSidebar);
    document.getElementById("sidebar-close-btn").addEventListener("click", closeMobileSidebar);
    document.getElementById("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

    // Day/Night theme toggle
    const themeToggleBtn = document.getElementById("theme-toggle-btn");
    if (themeToggleBtn) {
      themeToggleBtn.addEventListener("click", toggleTheme);
    }

    // Analyze form
    const titleInput = document.getElementById("input-title");
    const abstractInput = document.getElementById("input-abstract");
    titleInput.addEventListener("input", updateFormCounters);
    abstractInput.addEventListener("input", updateFormCounters);
    document.getElementById("analyze-form").addEventListener("submit", handleAnalyzeSubmit);

    document.getElementById("analyze-clear-btn").addEventListener("click", () => {
      titleInput.value = "";
      abstractInput.value = "";
      document.getElementById("title-error").textContent = "";
      document.getElementById("abstract-error").textContent = "";
      updateFormCounters();
    });

    document.getElementById("insert-sample-btn").addEventListener("click", () => {
      titleInput.value = "Federated Chest X-Ray Screening Using Differential Privacy";
      abstractInput.value =
        "This research designs a decentralized federated learning workflow across regional clinics to classify pulmonary abnormalities from DICOM chest radiographs without centralizing patient images. Differential privacy noise calibration and secure aggregation are benchmarked against centralized convolutional baselines.";
      updateFormCounters();
      document.getElementById("title-error").textContent = "";
      document.getElementById("abstract-error").textContent = "";
    });

    // Results actions
    document.getElementById("btn-analyze-another").addEventListener("click", () => navigateTo("analyze"));
    document.getElementById("btn-retry-external").addEventListener("click", async () => {
      if (!state.currentReport) return;
      const retryBtn = document.getElementById("btn-retry-external");
      const extLoading = document.getElementById("res-external-loading");
      retryBtn.disabled = true;
      extLoading.classList.remove("hidden");
      try {
        const res = await window.PredictorAPI.searchExternalResearch(
          state.currentReport.project_title,
          state.currentReport.project_abstract
        );
        state.currentReport.external_publications = res.publications || [];
        document.getElementById("stat-ext-count").textContent = String(res.total_publications || 0);
        const existingStatuses = (state.currentReport.methodology_statuses || []).filter(
          (s) => !["OpenAlex", "Crossref", "arXiv"].includes(s.component)
        );
        const updatedExtStatuses = (res.providers || []).map((p) => ({
          component: p.provider,
          status: p.from_cache && p.status === "success" ? "cached" : p.status,
          detail: p.message,
        }));
        state.currentReport.methodology_statuses = [...existingStatuses, ...updatedExtStatuses];
        window.PredictorUI.renderExternalPublications(
          state.currentReport.external_publications,
          state.currentReport.methodology_statuses
        );
        window.PredictorUI.renderMethodologyStatuses(state.currentReport.methodology_statuses);
        window.PredictorUI.showToast(`External search updated: ${res.total_publications} publication(s).`);
      } catch (err) {
        window.PredictorUI.showToast(err.message || "External search retry failed.", true);
      } finally {
        retryBtn.disabled = false;
        extLoading.classList.add("hidden");
      }
    });
    document.getElementById("btn-download-report").addEventListener("click", () => {
      if (!state.currentReport) return;
      const md = buildMarkdownReport(state.currentReport);
      downloadFile(
        `uniqueness_report_${state.currentReport.analysis_id.slice(0, 8)}.md`,
        md,
        "text/markdown;charset=utf-8"
      );
      window.PredictorUI.showToast("Markdown report downloaded.");
    });
    document.getElementById("btn-export-csv").addEventListener("click", () => {
      if (!state.currentReport) return;
      exportReportCsv(state.currentReport);
      window.PredictorUI.showToast("CSV export downloaded.");
    });
    document.getElementById("btn-copy-results").addEventListener("click", async () => {
      if (!state.currentReport) return;
      try {
        await navigator.clipboard.writeText(buildMarkdownReport(state.currentReport));
        window.PredictorUI.showToast("Analytical report copied to clipboard.");
      } catch (_err) {
        window.PredictorUI.showToast("Clipboard permission unavailable in this browser context.", true);
      }
    });

    // History filters
    let historyTimer = null;
    document.getElementById("history-search").addEventListener("input", () => {
      window.clearTimeout(historyTimer);
      historyTimer = window.setTimeout(loadHistory, 220);
    });
    document.getElementById("history-filter").addEventListener("change", loadHistory);
    document.getElementById("refresh-history-btn").addEventListener("click", loadHistory);

    // Dataset CSV upload
    const dropzone = document.getElementById("csv-dropzone");
    const fileInput = document.getElementById("csv-file-input");

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleSelectedCsvFile(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        handleSelectedCsvFile(fileInput.files[0]);
      }
    });

    document.getElementById("btn-preview-csv").addEventListener("click", () => runCsvUpload(true));
    document.getElementById("btn-import-csv").addEventListener("click", () => runCsvUpload(false));

    // Dashboard live connection verification button
    const verifyDashBtn = document.getElementById("btn-verify-dashboard");
    if (verifyDashBtn) {
      verifyDashBtn.addEventListener("click", async () => {
        verifyDashBtn.disabled = true;
        verifyDashBtn.textContent = "Verifying...";
        await refreshTelemetry(true);
        verifyDashBtn.textContent = "Verify Connections";
        verifyDashBtn.disabled = false;
        window.PredictorUI.showToast("Live status verification refreshed.");
      });
    }

    // Export Dataset CSV & Edit Modal
    const exportDsBtn = document.getElementById("btn-export-dataset");
    if (exportDsBtn) {
      exportDsBtn.addEventListener("click", () => {
        window.location.href = window.PredictorAPI.getDatasetExportUrl();
      });
    }
    const editCancelBtn = document.getElementById("edit-modal-cancel-btn");
    if (editCancelBtn) {
      editCancelBtn.addEventListener("click", closeEditRecordModal);
    }
    const editForm = document.getElementById("edit-record-form");
    if (editForm) {
      editForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const pid = document.getElementById("edit-rec-id").value.trim();
        const title = document.getElementById("edit-rec-title").value.trim();
        const abstract = document.getElementById("edit-rec-abstract").value.trim();
        try {
          await window.PredictorAPI.updateDatasetRecord(pid, {
            project_title: title,
            project_abstract: abstract,
          });
          closeEditRecordModal();
          window.PredictorUI.showToast(`Updated ${pid}.`);
          await refreshTelemetry(false);
          await loadDatasetView();
        } catch (err) {
          window.PredictorUI.showToast(err.message, true);
        }
      });
    }

    // Add single reference record
    document.getElementById("add-record-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const record = {
        project_id: document.getElementById("rec-id").value.trim(),
        project_title: document.getElementById("rec-title").value.trim(),
        project_abstract: document.getElementById("rec-abstract").value.trim(),
        overlap_label: document.getElementById("rec-label").value.trim() || null,
      };
      try {
        await window.PredictorAPI.addDatasetRecord(record);
        e.target.reset();
        window.PredictorUI.showToast(`Saved reference record ${record.project_id}.`);
        await refreshTelemetry();
        await loadDatasetView();
      } catch (err) {
        window.PredictorUI.showToast(err.message, true);
      }
    });

    // Dataset search
    let dsTimer = null;
    document.getElementById("dataset-search").addEventListener("input", () => {
      window.clearTimeout(dsTimer);
      dsTimer = window.setTimeout(loadDatasetView, 220);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    applyTheme(getStoredTheme(), false);
    bindEvents();
    updateFormCounters();
    refreshTelemetry();
  });
})(window, document);
