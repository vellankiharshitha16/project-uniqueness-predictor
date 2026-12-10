/**
 * API client wrapping Fetch calls to the FastAPI backend.
 */
(function (window) {
  "use strict";

  const STATIC_DEV_PORTS = new Set(["5500", "3000", "5173", "4173"]);
  const DEFAULT_API_BASE =
    window.location.protocol === "file:" || STATIC_DEV_PORTS.has(window.location.port)
      ? (window.API_BASE_URL || "http://127.0.0.1:8000")
      : "";

  async function request(path, options = {}) {
    const url = `${DEFAULT_API_BASE}${path}`;
    const config = { ...options };

    if (!(config.body instanceof FormData)) {
      config.headers = {
        "Content-Type": "application/json",
        Accept: "application/json",
        ...(config.headers || {}),
      };
    }

    let response;
    try {
      response = await fetch(url, config);
    } catch (_networkErr) {
      throw new Error("Unable to reach the backend API. Confirm FastAPI is running.");
    }

    let payload = null;
    try {
      payload = await response.json();
    } catch (_parseErr) {
      payload = null;
    }

    if (!response.ok) {
      let errMsg =
        payload?.error?.message ||
        payload?.detail ||
        `Request failed with status ${response.status}.`;
      if (!payload && (response.status === 502 || response.status === 504)) {
        errMsg =
          "Backend gateway timed out or restarted during processing. Local TF-IDF and cached models retry cleanly on your next request.";
      }
      const err = new Error(errMsg);
      err.status = response.status;
      err.details = payload?.error?.details || null;
      throw err;
    }

    return payload;
  }

  window.PredictorAPI = {
    getHealth() {
      return request("/api/health");
    },

    analyzeProject(projectTitle, projectAbstract, options = {}) {
      return request("/api/analyze", {
        method: "POST",
        body: JSON.stringify({
          project_title: projectTitle,
          project_abstract: projectAbstract,
          include_semantic: options.includeSemantic !== false,
          include_external_research: options.includeExternalResearch !== false,
          include_gemini: options.includeGemini !== false,
        }),
      });
    },

    searchExternalResearch(projectTitle, projectAbstract = "", providers = null) {
      return request("/api/research/search", {
        method: "POST",
        body: JSON.stringify({
          project_title: projectTitle,
          project_abstract: projectAbstract,
          providers,
        }),
      });
    },

    getHybridStatus(verifyGemini = false) {
      return request(`/api/hybrid/status?verify_gemini=${verifyGemini ? "true" : "false"}`);
    },

    getGeminiStatus(verify = true) {
      return request(`/api/gemini/status?verify=${verify ? "true" : "false"}`);
    },

    getHistory({ search = "", uniquenessBand = "" } = {}) {
      const params = new URLSearchParams();
      if (search.trim()) params.set("search", search.trim());
      if (uniquenessBand) params.set("uniqueness_band", uniquenessBand);
      const qs = params.toString();
      return request(`/api/history${qs ? `?${qs}` : ""}`);
    },

    getHistoryReport(analysisId) {
      return request(`/api/history/${encodeURIComponent(analysisId)}`);
    },

    deleteHistoryItem(analysisId) {
      return request(`/api/history/${encodeURIComponent(analysisId)}`, {
        method: "DELETE",
      });
    },

    uploadDataset(file, dryRun = false) {
      const formData = new FormData();
      formData.append("file", file);
      return request(`/api/dataset/upload?dry_run=${dryRun ? "true" : "false"}`, {
        method: "POST",
        body: formData,
      });
    },

    getDatasetStats() {
      return request("/api/dataset/stats");
    },

    getDatasetRecords(search = "") {
      const params = new URLSearchParams();
      if (search.trim()) params.set("search", search.trim());
      const qs = params.toString();
      return request(`/api/dataset/records${qs ? `?${qs}` : ""}`);
    },

    addDatasetRecord(record) {
      return request("/api/dataset/records", {
        method: "POST",
        body: JSON.stringify(record),
      });
    },

    updateDatasetRecord(projectId, record) {
      return request(`/api/dataset/records/${encodeURIComponent(projectId)}`, {
        method: "PUT",
        body: JSON.stringify(record),
      });
    },

    getDatasetExportUrl() {
      return `${DEFAULT_API_BASE}/api/dataset/export`;
    },

    deleteDatasetRecord(projectId) {
      return request(`/api/dataset/records/${encodeURIComponent(projectId)}`, {
        method: "DELETE",
      });
    },

    getModelStatus() {
      return request("/api/model/status");
    },

    trainModel(algorithm) {
      return request("/api/model/train", {
        method: "POST",
        body: JSON.stringify({ algorithm }),
      });
    },
  };
})(window);
