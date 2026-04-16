import { resolveArtifactUrl } from "../lib/api";
import { EmptyState } from "./EmptyState";
import { SectionCard } from "./SectionCard";
import { StatusBadge } from "./StatusBadge";
import { formatNumber, formatRatio, formatSeconds, windowRangeLabel } from "../lib/format";

const IMPORTANT_ARTIFACTS = [
  "final_comparison_json",
  "final_video_mp4",
  "beats_json",
  "pose_punches_json",
  "pose_summary_json",
  "metadata_json",
];

export function DiagnosticsAccordion({ isOpen, onToggle, job, artifacts, comparisonData, isComparisonLoading }) {
  const windowSummaries = comparisonData?.windows ?? [];
  const artifactEntries = IMPORTANT_ARTIFACTS.map((name) => artifacts?.[name]).filter(Boolean);

  return (
    <SectionCard
      eyebrow="Diagnostics"
      title="Windows, artifacts, and processing details"
      description="Expand this section to inspect the normalized windows, per-window score summaries, and direct artifact download links."
      actions={
        <button
          type="button"
          onClick={onToggle}
          className="rounded-full border border-outline px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:border-accent/60 hover:text-ink"
        >
          {isOpen ? "Collapse" : "Expand"}
        </button>
      }
    >
      {!isOpen ? (
        <div className="rounded-3xl bg-black/20 p-4 text-sm text-muted">
          Diagnostics are collapsed. Expand to inspect per-window scoring, normalized ranges, and artifact downloads.
        </div>
      ) : null}

      {isOpen && !job ? (
        <EmptyState
          title="No diagnostics available"
          message="Choose a job to inspect its windows, summary metadata, and server-generated artifacts."
        />
      ) : null}

      {isOpen && job ? (
        <div className="space-y-6">
          <div className="grid gap-4 xl:grid-cols-[0.95fr_1.05fr]">
            <div className="rounded-3xl bg-black/20 p-5">
              <p className="soft-label">Normalized Windows</p>
              <div className="mt-4 space-y-3">
                {job.options?.normalized_windows?.length ? (
                  job.options.normalized_windows.map((windowItem) => (
                    <div key={windowItem.index} className="rounded-2xl border border-outline bg-panel px-4 py-3">
                      <div className="flex items-center justify-between gap-3">
                        <span className="text-sm font-semibold text-ink">Window {windowItem.index}</span>
                        <span className="text-xs uppercase tracking-[0.16em] text-muted">
                          {formatSeconds(windowItem.duration_seconds)}
                        </span>
                      </div>
                      <p className="mt-2 text-sm text-muted">{windowRangeLabel(windowItem)}</p>
                    </div>
                  ))
                ) : (
                  <p className="text-sm text-muted">
                    No manual windows were provided. The backend used the full-duration default window.
                  </p>
                )}
              </div>
            </div>

            <div className="rounded-3xl bg-black/20 p-5">
              <p className="soft-label">Processing Metadata</p>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <DiagnosticStat label="Rendered Frames" value={formatNumber(job.summary?.rendered_frame_count)} />
                <DiagnosticStat label="Endcard Frames" value={formatNumber(job.summary?.endcard_frame_count)} />
                <DiagnosticStat label="Audio Mux" value={job.summary?.audio_mux_succeeded ? "Yes" : "No"} />
                <DiagnosticStat label="Window Count" value={formatNumber(job.summary?.comparison_window_count)} />
                <DiagnosticStat label="Perfect Window" value={formatSeconds(job.options?.perfect_window_seconds)} />
                <DiagnosticStat label="Good Window" value={formatSeconds(job.options?.good_window_seconds)} />
              </div>
            </div>
          </div>

          <div className="rounded-3xl bg-black/20 p-5">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="soft-label">Per-Window Scoreboard</p>
                <h3 className="mt-2 font-display text-xl font-semibold text-ink">Window summaries</h3>
              </div>
              {comparisonData?.summary ? (
                <div className="text-right">
                  <p className="soft-label">Aggregate</p>
                  <p className="mt-2 text-lg font-semibold text-gold">{comparisonData.summary.final_score_fraction}</p>
                  <p className="text-sm text-muted">{formatRatio(comparisonData.summary.final_score_ratio)}</p>
                </div>
              ) : null}
            </div>

            {isComparisonLoading ? <div className="mt-4 h-28 animate-pulse rounded-3xl bg-white/5" /> : null}

            {!isComparisonLoading && windowSummaries.length === 0 ? (
              <p className="mt-4 text-sm text-muted">
                The final comparison JSON has not loaded yet. Once it is available, each scoring window will appear here with its own summary.
              </p>
            ) : null}

            {!isComparisonLoading && windowSummaries.length > 0 ? (
              <div className="mt-4 grid gap-3 lg:grid-cols-2">
                {windowSummaries.map((windowItem) => (
                  <div key={windowItem.index} className="rounded-3xl border border-outline bg-panel px-4 py-4">
                    <div className="flex items-start justify-between gap-4">
                      <div>
                        <p className="soft-label">Window {windowItem.index}</p>
                        <p className="mt-2 text-sm text-muted">{windowRangeLabel(windowItem)}</p>
                      </div>
                      <StatusBadge value="completed" label={windowItem.summary?.score_fraction ?? "--"} />
                    </div>
                    <div className="mt-4 grid grid-cols-2 gap-3">
                      <WindowMetric label="Score Ratio" value={formatRatio(windowItem.summary?.score_ratio)} />
                      <WindowMetric label="Beats" value={formatNumber(windowItem.summary?.beat_count)} />
                      <WindowMetric label="Perfect" value={formatNumber(windowItem.summary?.perfect_count)} tone="text-gold" />
                      <WindowMetric label="Good" value={formatNumber(windowItem.summary?.good_count)} tone="text-success" />
                      <WindowMetric label="Miss" value={formatNumber(windowItem.summary?.miss_count)} tone="text-danger" />
                      <WindowMetric label="Punches" value={formatNumber(windowItem.summary?.total_punch_count)} />
                    </div>
                  </div>
                ))}
              </div>
            ) : null}
          </div>

          <div className="rounded-3xl bg-black/20 p-5">
            <p className="soft-label">Artifact Downloads</p>
            <div className="mt-4 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {artifactEntries.length > 0 ? (
                artifactEntries.map((artifact) => (
                  <a
                    key={artifact.artifact_name}
                    href={resolveArtifactUrl(artifact.download_url)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="rounded-3xl border border-outline bg-panel px-4 py-4 transition hover:border-accent/50 hover:bg-panelAlt"
                  >
                    <p className="soft-label">{artifact.artifact_name.replaceAll("_", " ")}</p>
                    <p className="mt-2 break-all text-sm font-semibold text-ink">{artifact.filename}</p>
                    <p className="mt-2 text-xs uppercase tracking-[0.16em] text-muted">{artifact.media_type}</p>
                  </a>
                ))
              ) : (
                <p className="text-sm text-muted">Artifacts will appear here after the server produces them.</p>
              )}
            </div>
          </div>
        </div>
      ) : null}
    </SectionCard>
  );
}

function DiagnosticStat({ label, value }) {
  return (
    <div className="rounded-2xl border border-outline bg-panel px-4 py-3">
      <p className="soft-label">{label}</p>
      <p className="mt-2 text-sm font-semibold text-ink">{value}</p>
    </div>
  );
}

function WindowMetric({ label, value, tone = "text-ink" }) {
  return (
    <div className="rounded-2xl bg-black/20 px-3 py-3">
      <p className="soft-label">{label}</p>
      <p className={`mt-2 text-lg font-semibold ${tone}`}>{value}</p>
    </div>
  );
}
