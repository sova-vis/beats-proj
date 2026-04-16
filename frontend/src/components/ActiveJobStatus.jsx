import { EmptyState } from "./EmptyState";
import { SectionCard } from "./SectionCard";
import { StatusBadge } from "./StatusBadge";
import { formatDateTime, formatStage } from "../lib/format";

const PIPELINE_STAGES = [
  "upload_received",
  "beat_detection",
  "pose_detection",
  "punch_detection",
  "comparison",
  "final_render",
  "completed",
];

export function ActiveJobStatus({ job, isLoading, onRefresh }) {
  return (
    <SectionCard
      eyebrow="Active Job"
      title="Queue and processing status"
      description="Track the selected job through the pipeline stages and inspect the current server-side state."
      actions={
        <button
          type="button"
          onClick={onRefresh}
          className="rounded-full border border-outline px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:border-accent/60 hover:text-ink"
        >
          Refresh Job
        </button>
      }
    >
      {isLoading && !job ? (
        <div className="grid gap-3 md:grid-cols-2">
          {Array.from({ length: 4 }).map((_, index) => (
            <div key={index} className="h-24 animate-pulse rounded-3xl bg-white/5" />
          ))}
        </div>
      ) : null}

      {!isLoading && !job ? (
        <EmptyState
          title="No active selection"
          message="Choose a recent job or submit a new one to see live stage updates and job metadata here."
        />
      ) : null}

      {job ? (
        <div className="space-y-5">
          <div className="grid gap-4 lg:grid-cols-[1.1fr_0.9fr]">
            <div className="rounded-3xl bg-black/20 p-5">
              <div className="flex flex-wrap items-center gap-3">
                <StatusBadge value={job.status} />
                <span className="rounded-full border border-outline px-3 py-1 text-xs font-semibold uppercase tracking-[0.18em] text-muted">
                  {formatStage(job.current_stage)}
                </span>
              </div>
              <p className="mt-4 text-sm leading-6 text-muted">
                The selected job file is <span className="font-semibold text-ink">{job.input_filename}</span>. Polling stays active while the job is queued or running.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <MetricBlock label="Created" value={formatDateTime(job.created_at)} />
              <MetricBlock label="Started" value={formatDateTime(job.started_at)} />
              <MetricBlock label="Finished" value={formatDateTime(job.finished_at)} />
            </div>
          </div>

          <div className="rounded-3xl bg-black/20 p-5">
            <div className="mb-5 flex items-center justify-between">
              <div>
                <p className="soft-label">Stage Progression</p>
                <h3 className="mt-2 font-display text-xl font-semibold text-ink">Pipeline stepper</h3>
              </div>
              <p className="text-sm text-muted">{formatStage(job.current_stage)}</p>
            </div>
            <div className="grid gap-3 md:grid-cols-7">
              {PIPELINE_STAGES.map((stage) => {
                const currentIndex = PIPELINE_STAGES.indexOf(job.current_stage);
                const stageIndex = PIPELINE_STAGES.indexOf(stage);
                const isCurrent = job.current_stage === stage;
                const isComplete = currentIndex > stageIndex || job.status === "completed";
                return (
                  <div
                    key={stage}
                    className={`rounded-3xl border px-3 py-4 text-center transition ${
                      isCurrent
                        ? "border-accent/60 bg-accent/10"
                        : isComplete
                          ? "border-success/30 bg-success/10"
                          : "border-outline bg-white/5"
                    }`}
                  >
                    <div
                      className={`mx-auto mb-3 flex h-9 w-9 items-center justify-center rounded-full text-sm font-bold ${
                        isCurrent
                          ? "bg-accent text-slate-950"
                          : isComplete
                            ? "bg-success text-slate-950"
                            : "bg-panel text-muted"
                      }`}
                    >
                      {stageIndex + 1}
                    </div>
                    <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
                      {formatStage(stage)}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      ) : null}
    </SectionCard>
  );
}

function MetricBlock({ label, value }) {
  return (
    <div className="rounded-3xl bg-black/20 p-4">
      <p className="soft-label">{label}</p>
      <p className="mt-2 text-sm font-semibold leading-6 text-ink">{value}</p>
    </div>
  );
}
