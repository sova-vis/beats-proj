const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

function apiUrl(path) {
  return API_BASE_URL ? `${API_BASE_URL}${path}` : path;
}

async function parseResponse(response) {
  if (response.ok) {
    return response.json();
  }

  let message = `Request failed with status ${response.status}`;
  try {
    const payload = await response.json();
    if (payload?.detail) {
      message = Array.isArray(payload.detail) ? payload.detail.join(", ") : String(payload.detail);
    }
  } catch {
    // Ignore JSON parse failures for error bodies.
  }

  throw new Error(message);
}

export async function fetchHealth() {
  const response = await fetch(apiUrl("/api/health"));
  return parseResponse(response);
}

export async function fetchJobs() {
  const response = await fetch(apiUrl("/api/jobs"));
  return parseResponse(response);
}

export async function fetchJobDetail(jobId) {
  const response = await fetch(apiUrl(`/api/jobs/${jobId}`));
  return parseResponse(response);
}

export async function fetchJobArtifacts(jobId) {
  const response = await fetch(apiUrl(`/api/jobs/${jobId}/artifacts`));
  return parseResponse(response);
}

export async function fetchJsonArtifact(downloadUrl) {
  const response = await fetch(downloadUrl);
  return parseResponse(response);
}

export async function fetchBeatData(jobId) {
  const artifacts = await fetchJobArtifacts(jobId);
  const beatsArtifact = artifacts["beats_json"];
  if (!beatsArtifact) {
    throw new Error("Beat data not available for this job");
  }
  return fetchJsonArtifact(beatsArtifact.download_url);
}

export async function createPunchBeatJob({ file, windows, perfectWindowSeconds, goodWindowSeconds }) {
  const formData = new FormData();
  formData.append("media_file", file);

  windows.forEach((windowValue) => {
    formData.append("window", windowValue);
  });

  if (perfectWindowSeconds !== undefined && perfectWindowSeconds !== null && perfectWindowSeconds !== "") {
    formData.append("perfect_window_seconds", String(perfectWindowSeconds));
  }
  if (goodWindowSeconds !== undefined && goodWindowSeconds !== null && goodWindowSeconds !== "") {
    formData.append("good_window_seconds", String(goodWindowSeconds));
  }

  const response = await fetch(apiUrl("/api/jobs/punch-beat"), {
    method: "POST",
    body: formData,
  });
  return parseResponse(response);
}

export function getApiBaseUrl() {
  return API_BASE_URL;
}

/**
 * Resolve an artifact download URL to an absolute URL.
 * The backend returns relative paths; the frontend must request the API origin.
 */
export function resolveArtifactUrl(url) {
  if (!url || typeof url !== "string") return url;
  if (url.startsWith("http://") || url.startsWith("https://")) return url;
  const base = API_BASE_URL || "";
  const path = url.startsWith("/") ? url : `/${url}`;
  return base ? `${base}${path}` : path;
}
