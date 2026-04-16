import { useRef, useState } from "react";

import { ErrorBanner } from "./ErrorBanner";
import { SectionCard } from "./SectionCard";

const DEFAULT_PERFECT = "0.25";
const DEFAULT_GOOD = "0.50";
const WINDOW_STEP = "0.001";
const ACCEPTED_VIDEO_EXTENSIONS = ".avi,.m4v,.mkv,.mov,.mp4,.mpeg,.mpg,.webm";

function buildEmptyWindowRow() {
  return { id: crypto.randomUUID(), start: "", end: "" };
}

function normalizeWindowRows(windowRows) {
  const normalized = [];
  const errors = [];

  windowRows.forEach((row, index) => {
    const start = row.start.trim();
    const end = row.end.trim();

    if (!start && !end) {
      return;
    }

    if (!start || !end) {
      errors.push(`Window ${index + 1} must include both start and end seconds.`);
      return;
    }

    const parsedStart = Number(start);
    const parsedEnd = Number(end);
    if (Number.isNaN(parsedStart) || Number.isNaN(parsedEnd)) {
      errors.push(`Window ${index + 1} must use valid numeric values.`);
      return;
    }
    if (parsedStart < 0) {
      errors.push(`Window ${index + 1} start must be zero or greater.`);
      return;
    }
    if (parsedEnd <= parsedStart) {
      errors.push(`Window ${index + 1} end must be greater than start.`);
      return;
    }

    normalized.push(`${parsedStart}-${parsedEnd}`);
  });

  return { normalized, errors };
}

export function JobCreateForm({ isSubmitting, submitError, onSubmit }) {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [windowRows, setWindowRows] = useState([buildEmptyWindowRow()]);
  const [perfectWindowSeconds, setPerfectWindowSeconds] = useState(DEFAULT_PERFECT);
  const [goodWindowSeconds, setGoodWindowSeconds] = useState(DEFAULT_GOOD);
  const [formErrors, setFormErrors] = useState([]);
  const [isDragging, setIsDragging] = useState(false);

  function updateWindowRow(rowId, field, value) {
    setWindowRows((rows) => rows.map((row) => (row.id === rowId ? { ...row, [field]: value } : row)));
  }

  function addWindowRow() {
    setWindowRows((rows) => [...rows, buildEmptyWindowRow()]);
  }

  function removeWindowRow(rowId) {
    setWindowRows((rows) => {
      if (rows.length === 1) {
        return [buildEmptyWindowRow()];
      }
      return rows.filter((row) => row.id !== rowId);
    });
  }

  function handleFileSelection(file) {
    setSelectedFile(file ?? null);
    setFormErrors([]);
  }

  async function handleSubmit(event) {
    event.preventDefault();

    const nextErrors = [];
    if (!selectedFile) {
      nextErrors.push("Select one video file before starting a job.");
    }

    const perfect = Number(perfectWindowSeconds);
    const good = Number(goodWindowSeconds);
    if (Number.isNaN(perfect) || perfect <= 0) {
      nextErrors.push("Perfect window must be a positive number.");
    }
    if (Number.isNaN(good) || good <= 0) {
      nextErrors.push("Good window must be a positive number.");
    }
    if (!Number.isNaN(perfect) && !Number.isNaN(good) && good < perfect) {
      nextErrors.push("Good window must be greater than or equal to perfect window.");
    }

    const normalizedWindows = normalizeWindowRows(windowRows);
    nextErrors.push(...normalizedWindows.errors);

    if (nextErrors.length) {
      setFormErrors(nextErrors);
      return;
    }

    setFormErrors([]);

    try {
      await onSubmit({
        file: selectedFile,
        windows: normalizedWindows.normalized,
        perfectWindowSeconds: perfect,
        goodWindowSeconds: good,
      });
      setSelectedFile(null);
      setWindowRows([buildEmptyWindowRow()]);
      setPerfectWindowSeconds(DEFAULT_PERFECT);
      setGoodWindowSeconds(DEFAULT_GOOD);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch {
      // Mutation error is shown by the parent.
    }
  }

  return (
    <SectionCard
      eyebrow="Create Job"
      title="Start a new punch-beat run"
      description="Upload one video, optionally define comparison windows in seconds, and let the server run the full pipeline end-to-end."
    >
      <form className="space-y-5" onSubmit={handleSubmit}>
        {(formErrors.length > 0 || submitError) && (
          <div className="space-y-3">
            {formErrors.length > 0 ? (
              <ErrorBanner
                title="Fix the form inputs"
                message={formErrors[0]}
                detail={formErrors.length > 1 ? `${formErrors.length - 1} more validation issues found.` : null}
              />
            ) : null}
            {submitError ? <ErrorBanner title="Server rejected the request" message={submitError} /> : null}
          </div>
        )}

        <div
          className={`rounded-[24px] border border-dashed px-5 py-6 transition ${
            isDragging
              ? "border-accent bg-accent/10"
              : "border-outline bg-[linear-gradient(180deg,rgba(255,255,255,0.05),rgba(255,255,255,0.02))]"
          }`}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setIsDragging(false);
            handleFileSelection(event.dataTransfer.files?.[0] ?? null);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_VIDEO_EXTENSIONS}
            className="hidden"
            onChange={(event) => handleFileSelection(event.target.files?.[0] ?? null)}
          />
          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
            <div className="space-y-2">
              <p className="soft-label">Video Upload</p>
              <h3 className="font-display text-2xl font-semibold text-ink">Drop a video here or pick one from disk.</h3>
              <p className="max-w-2xl text-sm leading-6 text-muted">
                Accepted formats: AVI, M4V, MKV, MOV, MP4, MPEG, MPG, and WEBM. V1 supports one file per job.
              </p>
            </div>
            <div className="flex flex-col gap-3 sm:flex-row">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded-full border border-accent/40 bg-accent/10 px-5 py-3 text-sm font-semibold text-ink transition hover:border-accent hover:bg-accent/18"
              >
                Choose video
              </button>
              {selectedFile ? (
                <button
                  type="button"
                  onClick={() => {
                    handleFileSelection(null);
                    if (fileInputRef.current) {
                      fileInputRef.current.value = "";
                    }
                  }}
                  className="rounded-full border border-outline px-5 py-3 text-sm font-semibold text-muted transition hover:border-white/20 hover:text-ink"
                >
                  Clear
                </button>
              ) : null}
            </div>
          </div>
          <div className="mt-5 rounded-2xl bg-black/25 p-4">
            <p className="soft-label">Selected file</p>
            <p className="mt-2 truncate text-sm font-semibold text-ink">
              {selectedFile ? `${selectedFile.name} (${(selectedFile.size / 1024 / 1024).toFixed(2)} MB)` : "No file selected yet"}
            </p>
          </div>
        </div>

        <div className="grid gap-5 xl:grid-cols-[1.25fr_0.75fr]">
          <div className="surface-panel-alt rounded-3xl p-5">
            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="soft-label">Comparison Windows</p>
                <h3 className="mt-2 font-display text-xl font-semibold text-ink">Manual scoring windows</h3>
                <p className="mt-2 text-sm leading-6 text-muted">
                  Leave every row blank if you want full-duration scoring. Otherwise add one or more start and end ranges in seconds.
                </p>
              </div>
              <button
                type="button"
                onClick={addWindowRow}
                className="rounded-full border border-outline px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:border-accent/60 hover:text-ink"
              >
                Add Window
              </button>
            </div>

            <div className="mt-5 space-y-3">
              {windowRows.map((row, index) => (
                <div key={row.id} className="rounded-2xl bg-black/20 p-4">
                  <div className="mb-3 flex items-center justify-between gap-3">
                    <p className="soft-label">Window {index + 1}</p>
                    <button
                      type="button"
                      onClick={() => removeWindowRow(row.id)}
                      className="text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:text-danger"
                    >
                      Remove
                    </button>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <label className="space-y-2">
                      <span className="text-sm font-medium text-muted">Start seconds</span>
                      <input
                        type="number"
                        min="0"
                        step={WINDOW_STEP}
                        value={row.start}
                        onChange={(event) => updateWindowRow(row.id, "start", event.target.value)}
                        className="w-full rounded-2xl border border-outline bg-panel px-4 py-3 text-sm text-ink outline-none transition focus:border-accent"
                        placeholder="5.000"
                      />
                    </label>
                    <label className="space-y-2">
                      <span className="text-sm font-medium text-muted">End seconds</span>
                      <input
                        type="number"
                        min="0"
                        step={WINDOW_STEP}
                        value={row.end}
                        onChange={(event) => updateWindowRow(row.id, "end", event.target.value)}
                        className="w-full rounded-2xl border border-outline bg-panel px-4 py-3 text-sm text-ink outline-none transition focus:border-accent"
                        placeholder="10.000"
                      />
                    </label>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="surface-panel-alt rounded-3xl p-5">
            <div>
              <p className="soft-label">Threshold Overrides</p>
              <h3 className="mt-2 font-display text-xl font-semibold text-ink">Perfect and good ranges</h3>
              <p className="mt-2 text-sm leading-6 text-muted">
                Perfect covers the tightest timing window. Good extends the match range before the punch is scored as a miss.
              </p>
            </div>

            <div className="mt-5 space-y-4">
              <label className="block space-y-2">
                <span className="text-sm font-medium text-muted">Perfect window seconds</span>
                <input
                  type="number"
                  min="0"
                  step={WINDOW_STEP}
                  value={perfectWindowSeconds}
                  onChange={(event) => setPerfectWindowSeconds(event.target.value)}
                  className="w-full rounded-2xl border border-outline bg-panel px-4 py-3 text-sm text-ink outline-none transition focus:border-accent"
                />
              </label>
              <label className="block space-y-2">
                <span className="text-sm font-medium text-muted">Good window seconds</span>
                <input
                  type="number"
                  min="0"
                  step={WINDOW_STEP}
                  value={goodWindowSeconds}
                  onChange={(event) => setGoodWindowSeconds(event.target.value)}
                  className="w-full rounded-2xl border border-outline bg-panel px-4 py-3 text-sm text-ink outline-none transition focus:border-accent"
                />
              </label>
              <button
                type="button"
                onClick={() => {
                  setPerfectWindowSeconds(DEFAULT_PERFECT);
                  setGoodWindowSeconds(DEFAULT_GOOD);
                }}
                className="rounded-full border border-outline px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:border-accent/60 hover:text-ink"
              >
                Reset Defaults
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-muted">
            Submitting a job starts the full beat, pose, punch, comparison, and final render pipeline on the server.
          </p>
          <button
            type="submit"
            disabled={isSubmitting}
            className="rounded-full bg-gradient-to-r from-accent to-cyan-300 px-6 py-3 text-sm font-bold uppercase tracking-[0.18em] text-slate-950 transition hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? "Submitting..." : "Start Punch-Beat Job"}
          </button>
        </div>
      </form>
    </SectionCard>
  );
}
