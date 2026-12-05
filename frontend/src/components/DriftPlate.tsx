import { useEffect, useRef } from "react";
import type { DriftPoint } from "../lib/data";

type Props = {
  baseline: DriftPoint[];
  candidate: DriftPoint[];
  interactive?: boolean;
  className?: string;
};

export function DriftPlate({ baseline, candidate, interactive, className }: Props) {
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const svg = ref.current;
    if (!svg) return;
    const dots = svg.querySelectorAll<SVGCircleElement>(".dot");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    dots.forEach((d, i) => {
      if (reduce) {
        d.style.opacity = "1";
        d.style.transform = "scale(1)";
        return;
      }
      d.style.opacity = "0";
      d.style.transform = "scale(0)";
      d.style.transformOrigin = "center";
      d.style.transition = `opacity .5s cubic-bezier(0.16,1,0.3,1) ${i * 12}ms, transform .5s cubic-bezier(0.16,1,0.3,1) ${i * 12}ms`;
      requestAnimationFrame(() => {
        d.style.opacity = "1";
        d.style.transform = "scale(1)";
      });
    });
  }, [baseline, candidate]);

  const toXY = (p: DriftPoint) => {
    const x = 50 + p.x * 42;
    const y = 50 - p.y * 42;
    return { x, y };
  };

  return (
    <svg
      ref={ref}
      className={className}
      viewBox="0 0 100 100"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Drift plate of baseline versus candidate response embeddings"
      style={{ width: "100%", height: "100%", display: "block" }}
    >
      <rect width="100" height="100" fill="#07090C" />
      {[20, 40, 60, 80].map((v) => (
        <g key={v}>
          <line x1={v} y1={0} x2={v} y2={100} stroke="rgba(230,237,232,.06)" />
          <line x1={0} y1={v} x2={100} y2={v} stroke="rgba(230,237,232,.06)" />
        </g>
      ))}
      <circle cx="50" cy="50" r="28" fill="none" stroke="rgba(200,245,66,.12)" />
      {baseline.map((p) => {
        const { x, y } = toXY(p);
        return (
          <circle
            key={`b-${p.id}`}
            className="dot"
            cx={x}
            cy={y}
            r={1.35}
            fill="#5CE1E6"
            opacity={0.85}
          >
            {interactive ? <title>{p.id} · baseline</title> : null}
          </circle>
        );
      })}
      {candidate.map((p) => {
        const { x, y } = toXY(p);
        return (
          <circle
            key={`c-${p.id}`}
            className="dot"
            cx={x}
            cy={y}
            r={1.5}
            fill="#C8F542"
            opacity={0.9}
          >
            {interactive ? <title>{p.id} · candidate</title> : null}
          </circle>
        );
      })}
    </svg>
  );
}
