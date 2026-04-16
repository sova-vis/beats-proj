import { resolveArtifactUrl } from "../lib/api";
import { EmptyState } from "./EmptyState";
import { SectionCard } from "./SectionCard";

export function FinalVideoPlayer({ job, artifact, isLoading }) {
  const isCompleted = job?.status === "completed";
  const downloadUrl = artifact ? resolveArtifactUrl(artifact.download_url) : null;

  return (
    <SectionCard
      eyebrow="Annotated Output"
      title="Final video result"
      description="The finished annotated MP4 is the main output. Download it directly once the server completes rendering."
      actions={
        downloadUrl ? (
          <a
            href={downloadUrl}
            className="rounded-full border border-accent/40 bg-accent/10 px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-ink transition hover:border-accent hover:bg-accent/16"
          >
            Download MP4
          </a>
        ) : null
      }
    >
      {isLoading && !artifact ? <div className="h-[420px] animate-pulse rounded-[28px] bg-white/5" /> : null}

      {!isLoading && !isCompleted ? (
        <EmptyState
          title="Waiting for a completed job"
          message="Select a completed job or submit a new one. The final annotated video will appear here as soon as rendering finishes."
        />
      ) : null}

      {isCompleted && artifact ? (
        <div className="space-y-4">
          <div className="overflow-hidden rounded-[28px] border border-outline bg-black shadow-glow">
            <video
              controls
              preload="metadata"
              src={downloadUrl}
              className="aspect-video w-full bg-black object-contain"
            />
          </div>
          <p className="text-sm leading-6 text-muted">
            This player streams the rendered artifact directly from the FastAPI job store. Use the download button if you want the original MP4 file.
          </p>
        </div>
      ) : null}
    </SectionCard>
  );
}
