import { useCallback, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { Boot } from "./components/Boot";
import { Cursor } from "./components/Cursor";
import { PixelTransition } from "./components/PixelTransition";
import { loadIndex } from "./lib/data";
import { DashboardPage } from "./pages/DashboardPage";
import { LandingPage } from "./pages/LandingPage";

export default function App() {
  const [booted, setBooted] = useState(false);
  const [totalPrompts, setTotalPrompts] = useState(0);
  const [tx, setTx] = useState<{ active: boolean; x: number; y: number; to: string }>({
    active: false,
    x: 0,
    y: 0,
    to: "",
  });
  const navigate = useNavigate();

  useEffect(() => {
    loadIndex().then((idx) => {
      if (!idx) return;
      setTotalPrompts(idx.evals.reduce((a, e) => a + (e.n || 0), 0));
    });
  }, []);

  const go = useCallback((to: string, e?: React.MouseEvent) => {
    const x = e?.clientX ?? window.innerWidth / 2;
    const y = e?.clientY ?? window.innerHeight / 2;
    setTx({ active: true, x, y, to });
  }, []);

  const onMid = useCallback(() => {
    if (tx.to) navigate(tx.to);
  }, [navigate, tx.to]);

  const onDone = useCallback(() => {
    setTx((t) => ({ ...t, active: false, to: "" }));
  }, []);

  const shell = useMemo(
    () => (
      <>
        <div className="site-grid" aria-hidden />
        <div className="site-grain" aria-hidden />
        <Cursor />
        <div className="app-shell">
          <Routes>
            <Route path="/" element={<LandingPage onNavigate={go} />} />
            <Route path="/eval/:id" element={<DashboardPage onNavigate={go} />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </div>
        <PixelTransition
          active={tx.active}
          x={tx.x}
          y={tx.y}
          onMid={onMid}
          onDone={onDone}
        />
      </>
    ),
    [go, onDone, onMid, tx]
  );

  return (
    <>
      {!booted && (
        <Boot totalPrompts={totalPrompts || 120} onDone={() => setBooted(true)} />
      )}
      {booted && shell}
    </>
  );
}
