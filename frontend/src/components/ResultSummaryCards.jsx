import { EmptyState } from "./EmptyState";
import { SectionCard } from "./SectionCard";
import { formatNumber, formatRatio } from "../lib/format";

const SUMMARY_CARDS = [
  { key: "final_score_fraction", label: "Final Score", accent: "text-gold", transform: (value) => value ?? "--" },
  { key: "final_score_ratio", label: "Score Ratio", accent: "text-accent", transform: formatRatio },
  { key: "beat_count", label: "Total Beats", accent: "text-ink", transform: formatNumber },
  { key: "punch_count", label: "Total Punches", accent: "text-ink", transform: formatNumber },
  { key: "compared_punch_count", label: "Compared Punches", accent: "text-ink", transform: formatNumber },
  { key: "perfect_count", label: "Perfect", accent: "text-gold", transform: formatNumber },
  { key: "good_count", label: "Good", accent: "text-success", transform: formatNumber },
  { key: "miss_count", label: "Miss", accent: "text-danger", transform: formatNumber },
];

export function ResultSummaryCards({ summary, isLoading, status }) {
  return (
    <SectionCard
      eyebrow="Final Result"
      title="Scoreboard and counts"
      description="These cards summarize the completed punch-beat comparison and the overall job output."
    >
      {isLoading && !summary ? (
        <div className="grid gap-3 sm:grid-cols-2">
          {Array.from({ length: 6 }).map((_, index) => (
            <div key={index} className="h-28 animate-pulse rounded-3xl bg-white/5" />
          ))}
        </div>
      ) : null}

      {!isLoading && (!summary || status !== "completed") ? (
        <EmptyState
          title="No completed summary yet"
          message="Once a job finishes, the final score, beat counts, punch counts, and comparison totals will appear here."
        />
      ) : null}

      {summary && status === "completed" ? (
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {SUMMARY_CARDS.map((item) => (
            <div key={item.key} className="rounded-3xl bg-black/20 p-4">
              <p className="soft-label">{item.label}</p>
              <p className={`mt-3 text-2xl font-semibold ${item.accent}`}>{item.transform(summary[item.key])}</p>
            </div>
          ))}
        </div>
      ) : null}
    </SectionCard>
  );
}
