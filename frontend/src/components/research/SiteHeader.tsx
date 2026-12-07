import { ArrowUpRight } from "lucide-react";
import { site } from "@/lib/site";

/** Names the app and links to its source, for visitors who arrive cold. */
export function SiteHeader() {
  return (
    <header className="border-atlas-border bg-atlas-surface flex shrink-0 items-center justify-between gap-4 border-b px-4 py-2.5">
      <div className="flex min-w-0 flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-3">
        <h1 className="text-atlas-text-primary text-sm font-semibold">
          {site.name}
        </h1>
        <p className="text-atlas-text-secondary text-xs">{site.tagline}</p>
      </div>
      <a
        href={site.repoUrl}
        target="_blank"
        rel="noopener noreferrer"
        className="text-atlas-text-secondary hover:text-atlas-text-primary flex shrink-0 items-center gap-1 text-xs"
      >
        GitHub
        <ArrowUpRight className="size-3.5" aria-hidden="true" />
      </a>
    </header>
  );
}
