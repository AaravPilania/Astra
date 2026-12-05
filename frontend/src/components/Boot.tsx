import { useEffect, useRef, useState } from "react";

type Props = { totalPrompts: number; onDone: () => void };

export function Boot({ totalPrompts, onDone }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [readout, setReadout] = useState("0");

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      onDone();
      return;
    }
    if (sessionStorage.getItem("astra-booted")) {
      onDone();
      return;
    }

    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const resize = () => {
      canvas.width = window.innerWidth * dpr;
      canvas.height = window.innerHeight * dpr;
      canvas.style.width = `${window.innerWidth}px`;
      canvas.style.height = `${window.innerHeight}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const cell = 10;
    const cols = Math.ceil(window.innerWidth / cell);
    const rows = Math.ceil(window.innerHeight / cell);
    const bayer = [
      [0, 8, 2, 10],
      [12, 4, 14, 6],
      [3, 11, 1, 9],
      [15, 7, 13, 5],
    ];

    const t0 = performance.now();
    const dur = 1300;
    let raf = 0;

    const frame = (now: number) => {
      const p = Math.min(1, (now - t0) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      ctx.fillStyle = "#07090C";
      ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < cols; x++) {
          const thr = bayer[y % 4][x % 4] / 16;
          const alive = 1 - eased < thr + 0.05;
          if (!alive) continue;
          const isNova = (x * 17 + y * 31) % 23 === 0;
          ctx.fillStyle = isNova ? "#C8F542" : "#E6EDE8";
          ctx.globalAlpha = 0.35 + thr * 0.65;
          ctx.fillRect(x * cell, y * cell, cell - 1, cell - 1);
        }
      }
      ctx.globalAlpha = 1;
      const count = Math.floor(eased * Math.max(totalPrompts, 1));
      setReadout(String(count).padStart(4, "0"));
      if (p < 1) raf = requestAnimationFrame(frame);
      else {
        sessionStorage.setItem("astra-booted", "1");
        onDone();
      }
    };
    raf = requestAnimationFrame(frame);
    window.addEventListener("resize", resize);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
    };
  }, [onDone, totalPrompts]);

  return (
    <div className="boot" aria-hidden>
      <canvas ref={canvasRef} />
      <div className="boot-readout mono">prompts · {readout}</div>
    </div>
  );
}
