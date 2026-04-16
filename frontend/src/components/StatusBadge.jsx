import { formatStatus } from "../lib/format";

const BADGE_STYLES = {
  queued: "border-white/10 bg-white/8 text-slate-200",
  running: "border-info/30 bg-info/12 text-info",
  completed: "border-success/30 bg-success/12 text-success",
  failed: "border-danger/30 bg-danger/12 text-danger",
  perfect: "border-gold/35 bg-gold/12 text-gold",
  good: "border-success/30 bg-success/12 text-success",
  miss: "border-danger/30 bg-danger/12 text-danger",
};

export function StatusBadge({ value, label = null }) {
  const normalized = typeof value === "string" ? value.toLowerCase() : "";
  const className = BADGE_STYLES[normalized] ?? "border-outline bg-white/5 text-ink";

  return (
    <span
      className={`inline-flex items-center rounded-full border px-3 py-1 text-[0.68rem] font-bold uppercase tracking-[0.22em] ${className}`}
    >
      {label ?? formatStatus(value)}
    </span>
  );
}
