"use client";

import { useCallback, useState } from "react";
import type { Paper } from "@/components";
import type { ClusterFocusHandler } from "@/lib/clusters";

/**
 * Which Research Atlas cluster is focused (-1: the unclustered papers).
 *
 * Pointer and keyboard focus are kept apart so neither clears the other:
 * sweeping the mouse across the list does not drop a cluster reached with
 * Tab. The pointer wins while it rests on a cluster. A cluster that a reload
 * removed counts as no focus, rather than leaving every paper faded.
 */
export function useClusterFocus(papers: Paper[]) {
  const [pointer, setPointer] = useState<number | null>(null);
  const [keyboard, setKeyboard] = useState<number | null>(null);

  const onClusterFocus: ClusterFocusHandler = useCallback(
    (clusterId, source) => {
      if (source === "pointer") setPointer(clusterId);
      else setKeyboard(clusterId);
    },
    []
  );

  const requested = pointer ?? keyboard;
  const focusedClusterId =
    requested !== null && papers.some((p) => p.cluster_id === requested)
      ? requested
      : null;

  return { focusedClusterId, onClusterFocus };
}
