/**
 * Helpers that name and place clusters for the Research Atlas.
 *
 * Clusters are told apart by number and position, not by colour: the palette
 * is a handful of greys, so the list and the 3D view share a two-digit number
 * and the view writes it next to each cluster.
 */

type Coords = readonly [number, number, number];

interface PlacedPaper {
  paper_id: string;
  coords: Coords;
}

/** Separator the backend puts between a label's terms. */
const LABEL_SEPARATOR = " · ";

/** Height above a cluster's highest paper at which its 3D label floats. */
const LABEL_LIFT = 0.25;

/**
 * Two-digit, one-based cluster number shown in the list and the 3D view.
 * @example clusterNumber(0) // "01"
 */
export function clusterNumber(clusterId: number): string {
  return String(clusterId + 1).padStart(2, "0");
}

/**
 * The leading term of a cluster label, short enough to float in 3D.
 * @example leadTerm("Human feedback · Preference · Reward") // "Human feedback"
 */
export function leadTerm(label: string): string {
  return label.split(LABEL_SEPARATOR)[0];
}

/** Mean position of a group of papers, or null for an empty group. */
export function centroid(papers: readonly PlacedPaper[]): Coords | null {
  if (papers.length === 0) return null;
  const sum = papers.reduce<[number, number, number]>(
    (acc, p) => [
      acc[0] + p.coords[0],
      acc[1] + p.coords[1],
      acc[2] + p.coords[2],
    ],
    [0, 0, 0]
  );
  return [
    sum[0] / papers.length,
    sum[1] / papers.length,
    sum[2] / papers.length,
  ];
}

/**
 * The paper closest to its cluster's centre, as an example of what the
 * cluster holds. Ties go to the paper listed first.
 */
export function representativePaper<T extends PlacedPaper>(
  papers: readonly T[]
): T | undefined {
  const centre = centroid(papers);
  if (centre === null) return undefined;
  const distance = (p: PlacedPaper) =>
    (p.coords[0] - centre[0]) ** 2 +
    (p.coords[1] - centre[1]) ** 2 +
    (p.coords[2] - centre[2]) ** 2;
  return papers.reduce((best, p) => (distance(p) < distance(best) ? p : best));
}

/**
 * Where a cluster's 3D label goes: above the centre of the cluster, clear of
 * its highest paper so the label does not cover the points it names.
 */
export function labelAnchor(papers: readonly PlacedPaper[]): Coords | null {
  const centre = centroid(papers);
  if (centre === null) return null;
  const top = Math.max(...papers.map((p) => p.coords[1]));
  return [centre[0], top + LABEL_LIFT, centre[2]];
}

/** How a cluster came into focus: pointing at it, or tabbing to it. */
export type ClusterFocusSource = "pointer" | "keyboard";

/** Reports that a cluster gained (its ID) or lost (null) focus. */
export type ClusterFocusHandler = (
  clusterId: number | null,
  source: ClusterFocusSource
) => void;
