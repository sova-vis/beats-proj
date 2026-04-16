export function EmptyState({ title, message }) {
  return (
    <div className="rounded-3xl border border-dashed border-outline bg-black/10 px-5 py-8 text-center">
      <h3 className="font-display text-xl font-semibold text-ink">{title}</h3>
      <p className="mx-auto mt-3 max-w-2xl text-sm leading-6 text-muted">{message}</p>
    </div>
  );
}
