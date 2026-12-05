import { useEffect, useRef } from "react";

type Props = {
  active: boolean;
  x: number;
  y: number;
  onMid?: () => void;
  onDone?: () => void;
};

export function PixelTransition({ active, x, y, onMid, onDone }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const midRef = useRef(false);

  useEffect(() => {
    if (!active) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      onMid?.();
      onDone?.();
      return;
    }
    midRef.current = false;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const dpr = Math.min(device.devicePixelRatio || 1, 2);
    canvas.width = window.innerWidth * dpr;
    canvas.height = window.innerHeight * dpr;
    canvas.style.width = `${window.innerWidth}px`;
    canvas.style.height = `${window.innerHeight}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const cell = 12;
    const cols = Math.ceil(window.innerWidth / cell);
    const rows = Math.ceil(window.innerHeight / cell);
    const bayer = [
      [0, 8, 2, 10],
      [12, 4, 14, 6],
      [3, 11, 1, 9],
      [15, 7, 13, 5],
    ];
    const maxDist = Math.hypot(window.innerWidth, window.innerHeight);

    const t0 = performance.now();
    const dur = 700;
    let raf = 0;

    const frame = (now: number) => {
      const p = Math.min(1, (now - t0) / dur);
      const bloom = p < 0.5 ? p * 2 : 1;
      const fade = p < 0.5 ? 0 : (p - 0.5) * 2;
      if (p >= 0.5 && !midRef.current) {
        midRef.current = true;
        onMid?.();
      }
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      for (let iy = 0; iy < rows; iy++) {
        for (let ix = 0; ix < cols; ix++) {
          const cx = ix * cell + cell / 2;
          const cy = iy * cell + cell / 2;
          const dist = Math.hypot(cx - x, cy - y) / maxDist;
          const thr = bayer[iy % 4][ix % 4] / 16;
          const appear = bloom > dist * 0.85 + thr * 0.25;
          const keep = fade < 1 - (dist * 0.7 + thr * 0.3);
          if (!appear || !keep) continue;
          ctx.fillStyle = "#C8F542";
          ctx.globalAlpha = 0.85;
          ctx.fillRect(ix * cell, iy * cell, cell - 1, cell - 1);
        }
      }
      ctx.globalAlpha = 1;
      if (p < 1) raf = requestAnimationFrame(frame);
      else onDone?.();
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [active, x, y, onMid, onDone]);

  if (!active) return null;
  return (
    <div className="pixel-overlay">
      <canvas ref={canvasRef} />
    </div>
  );
}
