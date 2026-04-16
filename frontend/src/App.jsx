import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ActiveJobStatus } from "./components/ActiveJobStatus";
import { BeatVisualization } from "./components/BeatVisualization";
import { DiagnosticsAccordion } from "./components/DiagnosticsAccordion";
import { EmptyState } from "./components/EmptyState";
import { ErrorBanner } from "./components/ErrorBanner";
import { FinalVideoPlayer } from "./components/FinalVideoPlayer";
import { JobCreateForm } from "./components/JobCreateForm";
import { RecentJobsList } from "./components/RecentJobsList";
import { ResultSummaryCards } from "./components/ResultSummaryCards";
import { SectionCard } from "./components/SectionCard";
import { StatusBadge } from "./components/StatusBadge";
import {
  createPunchBeatJob,
  fetchHealth,
  fetchJobArtifacts,
  fetchJobDetail,
  fetchJobs,
  fetchJsonArtifact,
  resolveArtifactUrl,
} from "./lib/api";
import { formatDateTime, formatRatio } from "./lib/format";

export default function App() {
  const queryClient = useQueryClient();
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: 10000,
  });

  const jobsQuery = useQuery({
    queryKey: ["jobs"],
    queryFn: fetchJobs,
    refetchInterval: 5000,
  });

  useEffect(() => {
    if (!selectedJobId && jobsQuery.data?.length) {
      setSelectedJobId(jobsQuery.data[0].job_id);
    }
  }, [jobsQuery.data, selectedJobId]);

  const selectedJobQuery = useQuery({
    queryKey: ["job", selectedJobId],
    enabled: Boolean(selectedJobId),
    queryFn: () => fetchJobDetail(selectedJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "queued" || status === "running" ? 2000 : false;
    },
  });

  const selectedArtifactsQuery = useQuery({
    queryKey: ["artifacts", selectedJobId],
    enabled: Boolean(selectedJobId),
    queryFn: () => fetchJobArtifacts(selectedJobId),
    refetchInterval: (query) => {
      const status = selectedJobQuery.data?.status;
      if (status === "queued" || status === "running") {
        return 2000;
      }
      const data = query.state.data;
      const hasArtifacts = Boolean(data && typeof data === "object" && Object.keys(data).length > 0);
      return hasArtifacts ? false : 4000;
    },
  });

  const artifacts = selectedArtifactsQuery.data ?? selectedJobQuery.data?.artifacts ?? {};
  const comparisonArtifact = artifacts.final_comparison_json ?? null;
  const finalVideoArtifact = artifacts.final_video_mp4 ?? null;

  const comparisonQuery = useQuery({
    queryKey: ["comparison-json", selectedJobId, comparisonArtifact?.download_url],
    enabled: Boolean(comparisonArtifact?.download_url),
    queryFn: () => fetchJsonArtifact(resolveArtifactUrl(comparisonArtifact.download_url)),
    staleTime: 30000,
  });

  const createJobMutation = useMutation({
    mutationFn: createPunchBeatJob,
    onSuccess: (job) => {
      setSelectedJobId(job.job_id);
      setDiagnosticsOpen(false);
      queryClient.invalidateQueries({ queryKey: ["jobs"] });
      queryClient.invalidateQueries({ queryKey: ["job", job.job_id] });
      queryClient.invalidateQueries({ queryKey: ["artifacts", job.job_id] });
    },
  });

  const selectedJob = selectedJobQuery.data ?? null;
  const selectedJobSummary = selectedJob?.summary ?? null;
  const isJobInFlight = selectedJob?.status === "queued" || selectedJob?.status === "running";

  function handleRefreshSelectedJob() {
    if (!selectedJobId) {
      return;
    }
    queryClient.invalidateQueries({ queryKey: ["job", selectedJobId] });
    queryClient.invalidateQueries({ queryKey: ["artifacts", selectedJobId] });
    queryClient.invalidateQueries({ queryKey: ["comparison-json", selectedJobId] });
    queryClient.invalidateQueries({ queryKey: ["jobs"] });
  }

  return (
    <div className="app-shell text-ink">
      <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col gap-6 px-4 py-6 sm:px-6 lg:px-8">
        <header className="surface-panel relative overflow-hidden rounded-[28px] p-6 shadow-glow sm:p-8">
          <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-accent/60 to-transparent" />
          <div className="grid gap-6 lg:grid-cols-[1.5fr_0.9fr] lg:items-end">
            <div className="space-y-4">
              <span className="soft-label">Punch-Beat Workstation</span>
              <div className="space-y-3">
                <h1 className="font-display text-4xl font-bold tracking-tight text-ink sm:text-5xl">
                  Upload a video, run the pipeline, and review the scored final output in one place.
                </h1>
                <p className="max-w-3xl text-sm leading-7 text-muted sm:text-base">
                  This frontend talks directly to the FastAPI worker, starts punch-beat jobs, tracks each stage,
                  and keeps the annotated result, score summary, windows, and downloadable artifacts together.
                </p>
              </div>
            </div>
            <div className="surface-panel-alt rounded-3xl p-5">
              <div className="flex items-start justify-between gap-4">
                <div className="space-y-1">
                  <p className="soft-label">Backend Health</p>
                  <div className="flex items-center gap-3">
                    <StatusBadge
                      value={healthQuery.isError ? "failed" : healthQuery.data?.status === "ok" ? "completed" : "queued"}
                    />
                    <span className="text-sm text-muted">
                      {healthQuery.isError ? healthQuery.error?.message ?? "Health check failed" : "Server responding"}
                    </span>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    queryClient.invalidateQueries({ queryKey: ["health"] });
                    queryClient.invalidateQueries({ queryKey: ["jobs"] });
                  }}
                  className="rounded-full border border-outline px-3 py-1.5 text-xs font-semibold uppercase tracking-[0.18em] text-muted transition hover:border-accent/60 hover:text-ink"
                >
                  Refresh
                </button>
              </div>
              <dl className="mt-5 grid grid-cols-2 gap-3 text-sm">
                <div className="rounded-2xl bg-black/20 p-3">
                  <dt className="soft-label">Worker</dt>
                  <dd className="mt-2 font-semibold text-ink">
                    {healthQuery.data?.worker_running ? "Running" : healthQuery.isError ? "--" : "Stopped"}
                  </dd>
                </div>
                <div className="rounded-2xl bg-black/20 p-3">
                  <dt className="soft-label">Queued Jobs</dt>
                  <dd className="mt-2 font-semibold text-ink">{healthQuery.data?.queued_job_count ?? "--"}</dd>
                </div>
                <div className="rounded-2xl bg-black/20 p-3">
                  <dt className="soft-label">Active Job</dt>
                  <dd className="mt-2 break-all font-semibold text-ink">
                    {healthQuery.data?.running_job_id ?? "--"}
                  </dd>
                </div>
                <div className="rounded-2xl bg-black/20 p-3">
                  <dt className="soft-label">Latest Sync</dt>
                  <dd className="mt-2 font-semibold text-ink">
                    {healthQuery.data ? formatDateTime(new Date().toISOString()) : "--"}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </header>

        <div className="grid gap-6 xl:grid-cols-[1.12fr_0.88fr]">
          <div className="space-y-6">
            <JobCreateForm
              isSubmitting={createJobMutation.isPending}
              submitError={createJobMutation.error?.message ?? null}
              onSubmit={(payload) => createJobMutation.mutateAsync(payload)}
            />

            <ActiveJobStatus
              job={selectedJob}
              isLoading={selectedJobQuery.isLoading}
              onRefresh={handleRefreshSelectedJob}
            />
          </div>

          <RecentJobsList
            jobs={jobsQuery.data ?? []}
            isLoading={jobsQuery.isLoading}
            selectedJobId={selectedJobId}
            onSelectJob={setSelectedJobId}
          />
        </div>

        {selectedJob?.status === "failed" && (
          <ErrorBanner
            title="Selected job failed"
            message={selectedJob.error_message ?? "The server returned a failure without an error message."}
            detail={selectedJob.failed_stage ? `Failed stage: ${selectedJob.failed_stage}` : null}
          />
        )}

        <div className="grid gap-6 lg:grid-cols-[1.4fr_0.85fr]">
          <FinalVideoPlayer
            job={selectedJob}
            artifact={finalVideoArtifact}
            isLoading={selectedJobQuery.isLoading || (isJobInFlight && selectedArtifactsQuery.isLoading)}
          />

          <div className="space-y-6">
            <ResultSummaryCards
              summary={selectedJobSummary}
              isLoading={selectedJobQuery.isLoading}
              status={selectedJob?.status ?? null}
            />

            <SectionCard
              eyebrow="Selection"
              title="Current job snapshot"
              description="A quick readout of the currently selected job and its scoring thresholds."
            >
              {selectedJob ? (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-2xl bg-black/20 p-4">
                    <p className="soft-label">Input</p>
                    <p className="mt-2 truncate text-sm font-semibold text-ink">{selectedJob.input_filename}</p>
                  </div>
                  <div className="rounded-2xl bg-black/20 p-4">
                    <p className="soft-label">Score</p>
                    <p className="mt-2 text-xl font-semibold text-ink">
                      {selectedJobSummary?.final_score_fraction ?? "--"}
                    </p>
                    <p className="mt-1 text-sm text-muted">{formatRatio(selectedJobSummary?.final_score_ratio)}</p>
                  </div>
                  <div className="rounded-2xl bg-black/20 p-4">
                    <p className="soft-label">Perfect Window</p>
                    <p className="mt-2 text-sm font-semibold text-ink">
                      {selectedJob.options?.perfect_window_seconds?.toFixed(2) ?? "--"}s
                    </p>
                  </div>
                  <div className="rounded-2xl bg-black/20 p-4">
                    <p className="soft-label">Good Window</p>
                    <p className="mt-2 text-sm font-semibold text-ink">
                      {selectedJob.options?.good_window_seconds?.toFixed(2) ?? "--"}s
                    </p>
                  </div>
                </div>
              ) : (
                <EmptyState
                  title="No job selected"
                  message="Choose a recent job or create a new one to inspect the result and scoring breakdown."
                />
              )}
            </SectionCard>
          </div>
        </div>

        <DiagnosticsAccordion
          isOpen={diagnosticsOpen}
          onToggle={() => setDiagnosticsOpen((value) => !value)}
          job={selectedJob}
          artifacts={artifacts}
          comparisonData={comparisonQuery.data ?? null}
          isComparisonLoading={comparisonQuery.isLoading}
        />

        <BeatVisualization jobId={selectedJobId} status={selectedJob?.status ?? null} />
      </div>
    </div>
  );
}
