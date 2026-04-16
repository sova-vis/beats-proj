import { useQuery } from "@tanstack/react-query";
import { fetchBeatData } from "../lib/api";
import { SectionCard } from "./SectionCard";
import { EmptyState } from "./EmptyState";

export function BeatVisualization({ jobId, status }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["beatData", jobId],
    queryFn: () => fetchBeatData(jobId),
    enabled: status === "completed" && !!jobId,
    staleTime: Infinity,
  });

  if (!jobId || status !== "completed") return null;

  if (isLoading) {
    return (
      <SectionCard eyebrow="Beats" title="Beat Detection" description="Loading beat data…">
        <div className="h-24 animate-pulse rounded-lg bg-white/5" />
      </SectionCard>
    );
  }

  if (error || !data) {
    return (
      <SectionCard eyebrow="Beats" title="Beat Detection" description="">
        <EmptyState title="Beat data unavailable" message={error?.message || "Could not load beat data"} />
      </SectionCard>
    );
  }

  const beats = data.beats || [];
  const summary = data.summary || {};
  const audio = data.audio || {};
  const diag = data.diagnostics || {};
  const duration = audio.duration_seconds || 0;
  const bpm = summary.estimated_bpm_from_hits
    ? Math.round(summary.estimated_bpm_from_hits)
    : diag.dp_bpm_used
    ? Math.round(diag.dp_bpm_used)
    : null;

  const avgInterval =
    beats.length > 1
      ? beats.reduce((s, _, i) => s + (i > 0 ? beats[i].time_seconds - beats[i - 1].time_seconds : 0), 0) /
        (beats.length - 1)
      : 0;

  return (
    <div className="space-y-6">
      {/* Summary cards */}
      <SectionCard
        eyebrow="Beats"
        title="Beat Detection Results"
        description="Counts and timing from the DP beat tracker"
      >
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl bg-black/20 p-4">
            <p className="soft-label">Total Beats</p>
            <p className="mt-2 text-2xl font-semibold text-accent">{beats.length}</p>
          </div>
          <div className="rounded-2xl bg-black/20 p-4">
            <p className="soft-label">Estimated BPM</p>
            <p className="mt-2 text-2xl font-semibold text-accent">{bpm ?? "—"}</p>
          </div>
          <div className="rounded-2xl bg-black/20 p-4">
            <p className="soft-label">Avg Interval</p>
            <p className="mt-2 text-2xl font-semibold text-accent">
              {avgInterval > 0 ? `${(avgInterval * 1000).toFixed(0)} ms` : "—"}
            </p>
          </div>
          <div className="rounded-2xl bg-black/20 p-4">
            <p className="soft-label">Audio Duration</p>
            <p className="mt-2 text-2xl font-semibold text-accent">{duration.toFixed(1)} s</p>
          </div>
        </div>
      </SectionCard>

      {/* Dotted beat timeline */}
      {beats.length > 0 && (
        <SectionCard
          eyebrow="Beats"
          title="Beat Timeline"
          description="Each dot is one detected beat — evenly spaced means good tempo tracking"
        >
          <BeatDotTimeline beats={beats} duration={duration} />
        </SectionCard>
      )}
    </div>
  );
}

function BeatDotTimeline({ beats, duration }) {
  const HEIGHT = 64;
  const DOT_R = 4;
  const PADDING = { left: 40, right: 16, top: 20, bottom: 24 };

  // We render SVG directly — no Recharts overhead needed for a simple dot plot.
  // Width is computed from container via viewBox so it's responsive.
  const VB_W = 1000;
  const plotW = VB_W - PADDING.left - PADDING.right;
  const plotH = HEIGHT - PADDING.top - PADDING.bottom;
  const cy = PADDING.top + plotH / 2;

  const toX = (t) => PADDING.left + (t / Math.max(duration, 0.001)) * plotW;

  // Tick marks: every 5 seconds
  const tickInterval = 5;
  const ticks = [];
  for (let t = 0; t <= duration; t += tickInterval) {
    ticks.push(t);
  }

  return (
    <svg
      viewBox={`0 0 ${VB_W} ${HEIGHT}`}
      className="w-full"
      style={{ height: HEIGHT * 1.5 }}
      aria-label="Beat timeline"
    >
      {/* Baseline */}
      <line
        x1={PADDING.left}
        y1={cy}
        x2={VB_W - PADDING.right}
        y2={cy}
        stroke="rgba(255,255,255,0.15)"
        strokeWidth={1}
      />

      {/* Time ticks */}
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={toX(t)}
            y1={cy - 6}
            x2={toX(t)}
            y2={cy + 6}
            stroke="rgba(255,255,255,0.25)"
            strokeWidth={1}
          />
          <text
            x={toX(t)}
            y={PADDING.top + plotH + 14}
            textAnchor="middle"
            fontSize={10}
            fill="rgba(255,255,255,0.4)"
          >
            {t}s
          </text>
        </g>
      ))}

      {/* Beat dots */}
      {beats.map((beat) => (
        <circle
          key={beat.index}
          cx={toX(beat.time_seconds)}
          cy={cy}
          r={DOT_R}
          fill="#FFD700"
          opacity={0.85}
        >
          <title>{`Beat ${beat.index} @ ${beat.time_seconds.toFixed(3)}s`}</title>
        </circle>
      ))}
    </svg>
  );
}
