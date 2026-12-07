"use client";

import { useMemo, type RefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { cn } from "@/lib/utils";
import {
  clusterNumber,
  labelAnchor,
  leadTerm,
  type ClusterFocusHandler,
} from "@/lib/clusters";
import type { Cluster, Paper } from "./PapersPanel";

/*
 * Cluster labels are plain DOM laid over the canvas, moved every frame to
 * where their 3D anchor projects. drei's <Html> would give each label its own
 * React root, and those roots race React's mount/unmount cycle (labels vanish
 * under StrictMode); a single overlay in the page's own tree has no such race
 * and keeps focus state, styling and tests ordinary.
 */

export interface PlacedClusterLabel {
  cluster: Cluster;
  anchor: readonly [number, number, number];
}

/** DOM node of each label, keyed by cluster ID, shared by overlay and tracker. */
export type LabelElements = RefObject<Map<number, HTMLDivElement>>;

/** Anchor every cluster that has papers, above the cluster's centre. */
export function useClusterLabelPlacement(
  clusters: Cluster[],
  papers: Paper[]
): PlacedClusterLabel[] {
  return useMemo(
    () =>
      clusters.flatMap((cluster) => {
        const anchor = labelAnchor(
          papers.filter((p) => p.cluster_id === cluster.id)
        );
        return anchor ? [{ cluster, anchor }] : [];
      }),
    [clusters, papers]
  );
}

interface ClusterLabelTrackerProps {
  placed: PlacedClusterLabel[];
  elements: LabelElements;
}

/**
 * Inside the canvas: projects each anchor through the camera and moves its
 * label there, hiding labels whose anchor is behind the camera.
 */
export function ClusterLabelTracker({
  placed,
  elements,
}: ClusterLabelTrackerProps) {
  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  // Reused every frame to avoid allocating in the render loop
  const projected = useMemo(() => new THREE.Vector3(), []);

  useFrame(() => {
    for (const { cluster, anchor } of placed) {
      const element = elements.current?.get(cluster.id);
      if (!element) continue;
      projected.set(anchor[0], anchor[1], anchor[2]).project(camera);
      const x = ((projected.x + 1) / 2) * size.width;
      const y = ((1 - projected.y) / 2) * size.height;
      element.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      element.style.visibility = projected.z < 1 ? "visible" : "hidden";
    }
  });

  return null;
}

interface ClusterLabelOverlayProps {
  placed: PlacedClusterLabel[];
  elements: LabelElements;
  /** Cluster being focused, from the list or a label (-1: unclustered) */
  focusedClusterId?: number | null;
  /** Called when the pointer enters (id) or leaves (null) a label */
  onClusterFocus?: ClusterFocusHandler;
}

/**
 * Outside the canvas: the labels themselves, number and lead term, matching
 * the papers list. Hovering a label focuses its cluster.
 */
export function ClusterLabelOverlay({
  placed,
  elements,
  focusedClusterId = null,
  onClusterFocus,
}: ClusterLabelOverlayProps) {
  return (
    // The list carries the same names for assistive technology
    <div
      className="pointer-events-none absolute inset-0 overflow-hidden"
      aria-hidden="true"
    >
      {placed.map(({ cluster }) => {
        const isFocused = focusedClusterId === cluster.id;
        const isMuted = focusedClusterId !== null && !isFocused;
        return (
          <div
            key={cluster.id}
            ref={(element) => {
              if (element) elements.current?.set(cluster.id, element);
              else elements.current?.delete(cluster.id);
            }}
            data-cluster-label={clusterNumber(cluster.id)}
            data-focused={isFocused || undefined}
            title={cluster.label}
            onPointerEnter={() => onClusterFocus?.(cluster.id, "pointer")}
            onPointerLeave={() => onClusterFocus?.(null, "pointer")}
            // Hidden until the tracker has placed it, so it never flashes at 0,0
            style={{ visibility: "hidden" }}
            className={cn(
              "border-atlas-border bg-atlas-surface/90 pointer-events-auto absolute top-0 left-0 flex cursor-default items-baseline gap-1.5 rounded-sm border px-1.5 py-0.5 text-[11px] leading-none whitespace-nowrap transition-opacity duration-200 select-none",
              isFocused && "z-10",
              isMuted ? "opacity-30" : "opacity-100"
            )}
          >
            <span className="text-atlas-text-secondary font-mono tabular-nums">
              {clusterNumber(cluster.id)}
            </span>
            <span
              className={cn(
                isFocused
                  ? "text-atlas-text-primary font-medium"
                  : "text-atlas-text-secondary"
              )}
            >
              {leadTerm(cluster.label)}
            </span>
          </div>
        );
      })}
    </div>
  );
}
