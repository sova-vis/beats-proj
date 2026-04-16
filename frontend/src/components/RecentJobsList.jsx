import { EmptyState } from "./EmptyState";
import { SectionCard } from "./SectionCard";
import { StatusBadge } from "./StatusBadge";
import { formatDateTime, formatRatio } from "../lib/format";

const MAX_RECENT_JOBS = 4;

export function RecentJobsList({ jobs, isLoading, selectedJobId, onSelectJob }) {
  const visibleJobs = jobs.slice(0, MAX_RECENT_JOBS);

  return (
    <SectionCard
      eyebrow="Recent Jobs"
      title="Job history"
      description="Select any recent job to replace the active result, diagnostics, and download links on this page."
      className="h-full"
    >
      {isLoading && jobs.length === 0 ? (
        <div className="space-y-3">
          {Array.from({ length: 5 }).map((_, index) => (
            <div key={index} className="h-28 animate-pulse rounded-3xl bg-white/5" />
          ))}
        </div>
      ) : null}

      {!isLoading && jobs.length === 0 ? (
        <EmptyState
          title="No jobs yet"
          message="Run your first punch-beat job from the form and it will appear here for quick re-selection."
        />
      ) : null}

      {visibleJobs.length > 0 ? (
        <div className="space-y-3">
          {visibleJobs.map((job) => {
            const isSelected = job.job_id === selectedJobId;
            return (
              <button
                key={job.job_id}
                type="button"
                onClick={() => onSelectJob(job.job_id)}
                className={`w-full rounded-[24px] border px-4 py-4 text-left transition ${
                  isSelected
                    ? "border-accent/60 bg-accent/10 shadow-glow"
                    : "border-outline bg-black/20 hover:border-accent/30 hover:bg-white/5"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-2">
                    <p className="truncate font-display text-lg font-semibold text-ink">{job.input_filename}</p>
                    <p className="text-xs uppercase tracking-[0.18em] text-muted">{formatDateTime(job.created_at)}</p>
                  </div>
                  <StatusBadge value={job.status} />
                </div>
                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                  <div className="rounded-2xl bg-black/20 px-3 py-3">
                    <p className="soft-label">Stage</p>
                    <p className="mt-2 text-sm font-semibold text-ink">{job.current_stage}</p>
                  </div>
                  <div className="rounded-2xl bg-black/20 px-3 py-3">
                    <p className="soft-label">Score</p>
                    <p className="mt-2 text-sm font-semibold text-ink">
                      {job.final_score_fraction ?? "--"}
                      {job.final_score_ratio !== null && job.final_score_ratio !== undefined
                        ? ` · ${formatRatio(job.final_score_ratio)}`
                        : ""}
                    </p>
                  </div>
                </div>
                {job.error_message ? <p className="mt-3 text-sm text-danger">{job.error_message}</p> : null}
              </button>
            );
          })}
        </div>
      ) : null}
    </SectionCard>
  );
}
