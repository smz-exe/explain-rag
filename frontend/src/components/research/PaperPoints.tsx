"use client";

import { useRef, useState, useMemo, useEffect, memo } from "react";
import { useFrame } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import * as THREE from "three";
import {
  getClusterAppearance,
  hexToThreeColor,
  visualization,
} from "@/lib/design-tokens";
import type { Paper } from "./PapersPanel";

interface PaperPointsProps {
  papers: Paper[];
  selectedPaperId?: string;
  highlightedPaperIds?: string[];
  /** Fade papers outside this cluster (-1: unclustered); none when null */
  focusedClusterId?: number | null;
  onPaperClick?: (paperId: string) => void;
  onPaperHover?: (paperId: string | null) => void;
}

/**
 * Renders paper points as spheres in 3D space.
 * Size based on chunk count, color based on cluster. Papers outside a
 * focused cluster fade back so the focused one stands out without colour.
 */
export function PaperPoints({
  papers,
  selectedPaperId,
  highlightedPaperIds = [],
  focusedClusterId = null,
  onPaperClick,
  onPaperHover,
}: PaperPointsProps) {
  return (
    <group>
      {papers.map((paper) => (
        <PaperPoint
          key={paper.paper_id}
          paper={paper}
          isSelected={paper.paper_id === selectedPaperId}
          isHighlighted={highlightedPaperIds.includes(paper.paper_id)}
          isDimmed={
            focusedClusterId !== null && paper.cluster_id !== focusedClusterId
          }
          onClick={onPaperClick}
          onHover={onPaperHover}
        />
      ))}
    </group>
  );
}

interface PaperPointProps {
  paper: Paper;
  isSelected: boolean;
  isHighlighted: boolean;
  isDimmed: boolean;
  onClick?: (paperId: string) => void;
  onHover?: (paperId: string | null) => void;
}

const PaperPoint = memo(function PaperPoint({
  paper,
  isSelected,
  isHighlighted,
  isDimmed,
  onClick,
  onHover,
}: PaperPointProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const materialRef = useRef<THREE.MeshStandardMaterial>(null);
  const [hovered, setHovered] = useState(false);

  // Cached Vector3 for animation to avoid allocations in useFrame
  const targetScaleRef = useRef(new THREE.Vector3(1, 1, 1));

  // Calculate size based on chunk count (normalized)
  const size = useMemo(() => {
    const normalized = Math.min(paper.chunk_count / 100, 1);
    return (
      visualization.pointSize.min +
      normalized * (visualization.pointSize.max - visualization.pointSize.min)
    );
  }, [paper.chunk_count]);

  // Memoize geometry args to prevent recreation
  const sphereArgs = useMemo(
    () => [size, 16, 16] as [number, number, number],
    [size]
  );

  const ringArgs = useMemo(
    () => [size * 1.4, size * 1.6, 32] as [number, number, number],
    [size]
  );

  // Get cluster appearance (color + material properties)
  const appearance = useMemo(
    () => getClusterAppearance(paper.cluster_id),
    [paper.cluster_id]
  );
  const baseColor = useMemo(
    () => hexToThreeColor(appearance.color),
    [appearance.color]
  );

  // Cleanup cursor on unmount - always reset regardless of hover state
  useEffect(() => {
    return () => {
      document.body.style.cursor = "auto";
    };
  }, []);

  // Animate scale on hover/selection and fade in or out of focus
  useFrame(() => {
    if (!meshRef.current) return;
    const targetScale = hovered || isSelected ? 1.3 : 1;
    targetScaleRef.current.set(targetScale, targetScale, targetScale);
    meshRef.current.scale.lerp(targetScaleRef.current, 0.1);

    const material = materialRef.current;
    if (!material) return;
    const targetOpacity = isDimmed ? visualization.focus.dimmedOpacity : 1;
    const remaining = targetOpacity - material.opacity;
    if (Math.abs(remaining) > 0.001) {
      material.opacity += remaining * visualization.focus.fadeRate;
    }
  });

  const handlePointerOver = () => {
    setHovered(true);
    onHover?.(paper.paper_id);
    document.body.style.cursor = "pointer";
  };

  const handlePointerOut = () => {
    setHovered(false);
    onHover?.(null);
    document.body.style.cursor = "auto";
  };

  const handleClick = () => {
    onClick?.(paper.paper_id);
  };

  return (
    <mesh
      ref={meshRef}
      position={paper.coords}
      onPointerOver={handlePointerOver}
      onPointerOut={handlePointerOut}
      onClick={handleClick}
    >
      <sphereGeometry args={sphereArgs} />
      {/* Always transparent: toggling it at runtime would force a shader
          recompile. A faded paper stops writing depth so the focused
          cluster behind it still shows through. */}
      <meshStandardMaterial
        ref={materialRef}
        transparent
        depthWrite={!isDimmed}
        color={baseColor}
        emissive={isHighlighted ? baseColor : 0x000000}
        emissiveIntensity={isHighlighted ? 0.3 : 0}
        roughness={appearance.material.roughness}
        metalness={appearance.material.metalness}
      />

      {/* Tooltip on hover */}
      {hovered && (
        <Html
          position={[0, size + 0.1, 0]}
          center
          style={{ pointerEvents: "none" }}
        >
          <div className="rounded bg-black/80 px-2 py-1 text-xs whitespace-nowrap text-white shadow-lg">
            <p className="max-w-50 truncate font-medium">{paper.title}</p>
            <p className="text-white/70">
              {paper.arxiv_id} · {paper.chunk_count} chunks
            </p>
          </div>
        </Html>
      )}

      {/* Selection ring */}
      {isSelected && (
        <mesh>
          <ringGeometry args={ringArgs} />
          <meshBasicMaterial
            color={0x000000}
            side={THREE.DoubleSide}
            transparent
            opacity={isDimmed ? visualization.focus.dimmedOpacity : 1}
          />
        </mesh>
      )}
    </mesh>
  );
});
