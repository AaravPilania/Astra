import { useEffect } from "react";

export function Cursor() {
  useEffect(() => {
    const fine = window.matchMedia("(pointer: fine)").matches;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!fine || reduce) return;

    const dot = document.createElement("div");
    dot.className = "site-cursor-dot";
    const ring = document.createElement("div");
    ring.className = "site-cursor-ring";
    const label = document.createElement("span");
    ring.appendChild(label);
    document.body.appendChild(dot);
    document.body.appendChild(ring);
    document.body.style.cursor = "none";

    let x = 0,
      y = 0,
      rx = 0,
      ry = 0;
    let verb = "";

    const onMove = (e: MouseEvent) => {
      x = e.clientX;
      y = e.clientY;
      const el = (e.target as HTMLElement)?.closest?.("[data-cursor]") as HTMLElement | null;
      verb = el?.dataset.cursor || "";
      ring.classList.toggle("is-hot", Boolean(verb));
      label.textContent = verb;
    };

    let raf = 0;
    const loop = () => {
      rx += (x - rx) * 0.18;
      ry += (y - ry) * 0.18;
      dot.style.transform = `translate3d(${x}px, ${y}px, 0)`;
      ring.style.transform = `translate3d(${rx}px, ${ry}px, 0)${verb ? " scale(2)" : ""}`;
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    window.addEventListener("mousemove", onMove);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("mousemove", onMove);
      dot.remove();
      ring.remove();
      document.body.style.cursor = "";
    };
  }, []);

  return null;
}
