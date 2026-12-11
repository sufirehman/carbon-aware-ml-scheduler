import type { ReactNode } from "react";

export function PageHeader({
  title,
  description,
  badge,
  action,
  eyebrow,
}: {
  title: ReactNode;
  description?: ReactNode;
  badge?: ReactNode;
  action?: ReactNode;
  eyebrow?: ReactNode;
}) {
  return (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div className="min-w-0">
        {eyebrow && <div className="mb-2 text-[15px] text-ink-2">{eyebrow}</div>}
        <h1 className="text-3xl font-bold tracking-tight text-ink md:text-[34px]">{title}</h1>
        {(description || badge) && (
          <div className="mt-2 flex flex-wrap items-center gap-3 text-base text-ink-2">
            {description && <span>{description}</span>}
            {badge}
          </div>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
