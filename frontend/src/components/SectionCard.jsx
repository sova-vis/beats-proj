export function SectionCard({ eyebrow, title, description, actions = null, children, className = "" }) {
  return (
    <section className={`surface-panel rounded-[26px] p-5 sm:p-6 ${className}`.trim()}>
      {(eyebrow || title || description || actions) && (
        <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="space-y-2">
            {eyebrow ? <p className="soft-label">{eyebrow}</p> : null}
            {title ? <h2 className="font-display text-2xl font-semibold text-ink">{title}</h2> : null}
            {description ? <p className="max-w-3xl text-sm leading-6 text-muted">{description}</p> : null}
          </div>
          {actions ? <div className="shrink-0">{actions}</div> : null}
        </div>
      )}
      {children}
    </section>
  );
}
