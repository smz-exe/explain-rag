"use client";

import { useId, useState, useMemo, type FocusEvent } from "react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  clusterNumber,
  representativePaper,
  type ClusterFocusHandler,
  type ClusterFocusSource,
} from "@/lib/clusters";
import { ErrorDisplay } from "@/components/ErrorDisplay";

export interface Paper {
  paper_id: string;
  arxiv_id: string;
  title: string;
  coords: [number, number, number];
  cluster_id: number;
  chunk_count: number;
}

export interface Cluster {
  id: number;
  label: string;
  paper_ids: string[];
}

interface PapersPanelProps {
  papers: Paper[];
  clusters: Cluster[];
  /** Currently selected paper ID */
  selectedPaperId?: string;
  /** Callback when a paper is clicked */
  onPaperSelect?: (paperId: string) => void;
  /** Callback when "Ask about this paper" is clicked */
  onAskAboutPaper?: (paper: Paper) => void;
  /** Cluster the pointer or keyboard is on, here or in the 3D view (-1: unclustered) */
  focusedClusterId?: number | null;
  /** Called when the pointer or keyboard enters (id) or leaves (null) a cluster */
  onClusterFocus?: ClusterFocusHandler;
  /** Loading state */
  isLoading?: boolean;
  /** Set when papers or clusters failed to load */
  error?: Error | null;
  /** Retry loading after an error */
  onRetry?: () => void;
  className?: string;
}

/**
 * Papers panel with collapsible cluster sections.
 * Shows papers grouped by semantic clusters with chunk counts.
 */
export function PapersPanel({
  papers,
  clusters,
  selectedPaperId,
  onPaperSelect,
  onAskAboutPaper,
  focusedClusterId,
  onClusterFocus,
  isLoading,
  error,
  onRetry,
  className,
}: PapersPanelProps) {
  // Create a stable key from cluster IDs to detect when clusters change
  const clusterKey = useMemo(
    () => clusters.map((c) => c.id).join(","),
    [clusters]
  );

  const [expandedClusters, setExpandedClusters] = useState<Set<number>>(
    () => new Set(clusters.map((c) => c.id))
  );
  const [prevClusterKey, setPrevClusterKey] = useState(clusterKey);

  // Sync expanded clusters when clusters prop changes (React-recommended pattern)
  if (clusterKey !== prevClusterKey) {
    setPrevClusterKey(clusterKey);
    setExpandedClusters(new Set(clusters.map((c) => c.id)));
  }

  const toggleCluster = (clusterId: number) => {
    setExpandedClusters((prev) => {
      const next = new Set(prev);
      if (next.has(clusterId)) {
        next.delete(clusterId);
      } else {
        next.add(clusterId);
      }
      return next;
    });
  };

  // Group papers by cluster
  const papersByCluster = new Map<number, Paper[]>();
  const unclusteredPapers: Paper[] = [];

  for (const paper of papers) {
    if (paper.cluster_id < 0) {
      unclusteredPapers.push(paper);
    } else {
      const existing = papersByCluster.get(paper.cluster_id) ?? [];
      papersByCluster.set(paper.cluster_id, [...existing, paper]);
    }
  }

  if (isLoading) {
    return (
      <div className={cn("p-4", className)}>
        <div className="space-y-3">
          {[1, 2, 3].map((i) => (
            <div key={i} className="animate-pulse">
              <div className="bg-atlas-border mb-2 h-4 w-24 rounded" />
              <div className="space-y-2 pl-3">
                <div className="bg-atlas-border h-12 rounded" />
                <div className="bg-atlas-border h-12 rounded" />
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className={cn("p-4", className)}>
        <ErrorDisplay error={error} onRetry={onRetry} />
      </div>
    );
  }

  if (papers.length === 0) {
    return (
      <div className={cn("p-4", className)}>
        <div className="text-atlas-text-secondary py-8 text-center">
          <p className="mb-1 text-sm">No papers in the collection yet</p>
          <p className="text-xs opacity-60">
            Papers will appear here as the reading list grows
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className={cn("p-2", className)}>
      <div className="mb-2 px-2">
        <p className="text-atlas-text-secondary text-xs">
          {papers.length} paper{papers.length !== 1 ? "s" : ""} in{" "}
          {clusters.length} cluster{clusters.length !== 1 ? "s" : ""}
        </p>
      </div>

      <div className="space-y-1">
        {clusters.map((cluster) => {
          const clusterPapers = papersByCluster.get(cluster.id) ?? [];
          if (clusterPapers.length === 0) return null;
          const isExpanded = expandedClusters.has(cluster.id);

          return (
            <ClusterSection
              key={cluster.id}
              marker={clusterNumber(cluster.id)}
              title={cluster.label}
              // A lone paper is listed right below; naming it twice says nothing
              example={
                clusterPapers.length > 1
                  ? representativePaper(clusterPapers)?.title
                  : undefined
              }
              ariaLabel={`${isExpanded ? "Collapse" : "Expand"} cluster: ${cluster.label}`}
              papers={clusterPapers}
              isExpanded={isExpanded}
              onToggle={() => toggleCluster(cluster.id)}
              isFocused={focusedClusterId === cluster.id}
              onFocusChange={(focused, source) =>
                onClusterFocus?.(focused ? cluster.id : null, source)
              }
              selectedPaperId={selectedPaperId}
              onPaperSelect={onPaperSelect}
              onAskAboutPaper={onAskAboutPaper}
            />
          );
        })}

        {unclusteredPapers.length > 0 && (
          <ClusterSection
            marker="··"
            title="Unclustered"
            isMuted
            ariaLabel={`${expandedClusters.has(-1) ? "Collapse" : "Expand"} unclustered papers`}
            papers={unclusteredPapers}
            isExpanded={expandedClusters.has(-1)}
            onToggle={() => toggleCluster(-1)}
            isFocused={focusedClusterId === -1}
            onFocusChange={(focused, source) =>
              onClusterFocus?.(focused ? -1 : null, source)
            }
            selectedPaperId={selectedPaperId}
            onPaperSelect={onPaperSelect}
            onAskAboutPaper={onAskAboutPaper}
          />
        )}
      </div>
    </div>
  );
}

interface ClusterSectionProps {
  /** Two-digit number shared with the 3D view's label */
  marker: string;
  title: string;
  /** Title of a paper near the cluster's centre, shown as an example */
  example?: string;
  /** Grey out the title, for the unclustered group */
  isMuted?: boolean;
  ariaLabel: string;
  papers: Paper[];
  isExpanded: boolean;
  onToggle: () => void;
  isFocused: boolean;
  onFocusChange: (focused: boolean, source: ClusterFocusSource) => void;
  selectedPaperId?: string;
  onPaperSelect?: (paperId: string) => void;
  onAskAboutPaper?: (paper: Paper) => void;
}

/**
 * One collapsible group of papers. Pointer or keyboard focus anywhere in it,
 * header or papers, focuses the cluster in the 3D view.
 */
function ClusterSection({
  marker,
  title,
  example,
  isMuted,
  ariaLabel,
  papers,
  isExpanded,
  onToggle,
  isFocused,
  onFocusChange,
  selectedPaperId,
  onPaperSelect,
  onAskAboutPaper,
}: ClusterSectionProps) {
  const exampleId = useId();

  // A click also focuses the header, but only focus the user can see (from
  // the keyboard) should keep the cluster focused once the pointer leaves
  const handleFocus = (e: FocusEvent<HTMLDivElement>) => {
    if (e.target instanceof Element && e.target.matches(":focus-visible")) {
      onFocusChange(true, "keyboard");
    }
  };

  // Moving focus between elements inside the section is not leaving it
  const handleBlur = (e: FocusEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget)) {
      onFocusChange(false, "keyboard");
    }
  };

  return (
    <div
      // Pointer events, like the 3D labels: pointer and mouse events fire in
      // separate passes, so mixing them can apply a leave after an enter
      onPointerEnter={() => onFocusChange(true, "pointer")}
      onPointerLeave={() => onFocusChange(false, "pointer")}
      onFocus={handleFocus}
      onBlur={handleBlur}
    >
      <Collapsible open={isExpanded} onOpenChange={onToggle}>
        <CollapsibleTrigger asChild>
          <button
            className={cn(
              "hover:bg-atlas-background flex w-full items-start gap-2 rounded px-2 py-1.5 text-left transition-colors",
              isFocused && "bg-atlas-background"
            )}
            type="button"
            aria-expanded={isExpanded}
            aria-label={ariaLabel}
            aria-describedby={example ? exampleId : undefined}
            data-cluster-header={marker}
            data-focused={isFocused || undefined}
          >
            <span
              className="text-atlas-text-secondary w-5 shrink-0 pt-px font-mono text-xs tabular-nums"
              aria-hidden="true"
            >
              {marker}
            </span>
            <span className="min-w-0 flex-1">
              <span
                className={cn(
                  "block truncate text-sm",
                  isMuted
                    ? "text-atlas-text-secondary"
                    : "text-atlas-text-primary font-medium"
                )}
                title={title}
              >
                {title}
              </span>
              {example && (
                <span
                  id={exampleId}
                  className="text-atlas-text-secondary block truncate text-xs"
                  title={example}
                >
                  e.g. {example}
                </span>
              )}
            </span>
            <span className="text-atlas-text-secondary pt-0.5 text-xs">
              {papers.length}
            </span>
            <ChevronIcon isOpen={isExpanded} />
          </button>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div className="space-y-0.5 py-1 pl-7">
            {papers.map((paper) => (
              <PaperItem
                key={paper.paper_id}
                paper={paper}
                isSelected={selectedPaperId === paper.paper_id}
                onSelect={onPaperSelect}
                onAsk={onAskAboutPaper}
              />
            ))}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </div>
  );
}

interface PaperItemProps {
  paper: Paper;
  isSelected?: boolean;
  onSelect?: (paperId: string) => void;
  onAsk?: (paper: Paper) => void;
}

function PaperItem({ paper, isSelected, onSelect, onAsk }: PaperItemProps) {
  return (
    <div
      className={cn(
        "group rounded px-2 py-1.5 transition-colors",
        isSelected
          ? "bg-atlas-accent/5 border-atlas-accent border-l-2"
          : "hover:bg-atlas-background"
      )}
    >
      <button
        type="button"
        className="w-full text-left"
        onClick={() => onSelect?.(paper.paper_id)}
      >
        <p
          className={cn(
            "line-clamp-2 text-sm",
            isSelected
              ? "text-atlas-text-primary font-medium"
              : "text-atlas-text-primary"
          )}
        >
          {paper.title}
        </p>
        <div className="mt-0.5 flex items-center gap-2">
          <span className="text-atlas-text-secondary font-mono text-xs">
            {paper.arxiv_id}
          </span>
          <span className="text-atlas-text-secondary text-xs opacity-60">
            {paper.chunk_count} chunks
          </span>
        </div>
      </button>
      {onAsk && (
        <Button
          variant="ghost"
          size="sm"
          className="text-atlas-text-secondary hover:text-atlas-accent mt-1 h-6 px-2 text-xs opacity-0 transition-opacity group-hover:opacity-100"
          onClick={(e) => {
            e.stopPropagation();
            onAsk(paper);
          }}
        >
          Ask about this paper
        </Button>
      )}
    </div>
  );
}

function ChevronIcon({ isOpen }: { isOpen: boolean }) {
  return (
    <svg
      className={cn(
        "text-atlas-text-secondary mt-0.5 h-4 w-4 shrink-0 transition-transform",
        isOpen && "rotate-90"
      )}
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeWidth={2}
    >
      <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
    </svg>
  );
}
