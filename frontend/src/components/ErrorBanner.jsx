export function ErrorBanner({ title, message, detail = null }) {
  return (
    <div className="rounded-3xl border border-danger/30 bg-danger/10 p-5">
      <div className="space-y-2">
        <p className="soft-label text-danger">Error</p>
        <h2 className="font-display text-2xl font-semibold text-ink">{title}</h2>
        <p className="text-sm leading-6 text-rose-100/90">{message}</p>
        {detail ? <p className="text-sm font-medium text-danger">{detail}</p> : null}
      </div>
    </div>
  );
}
