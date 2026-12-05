import type { JudgeEval, JudgeTrain } from "../lib/data";
import { fmtNum, fmtPct } from "../lib/data";

type Props = {
  train: JudgeTrain | null;
  evalData: JudgeEval | null;
};

export function JudgeCharts({ train, evalData }: Props) {
  if (!train && !evalData) {
    return (
      <p className="missing">
        Judge training JSON not exported yet. Run scripts/train_judge.py and
        scripts/eval_judge.py, then scripts/export_frontend_data.py.
      </p>
    );
  }

  const history = train?.history || [];
  const maxLoss = Math.max(
    0.01,
    ...history.map((h) => h.train_loss || 0),
    ...history.map((h) => h.val_loss || 0)
  );
  // Support both schemas: models{} (pref ranker eval) and base/finetuned (LoRA eval)
  const models = (evalData as { models?: Record<string, { agreement?: number | null; bootstrap_95ci?: { lo?: number | null; hi?: number | null } }> })?.models;
  const bars = models
    ? Object.entries(models).map(([key, m]) => ({
        label: key.replace(/_/g, " "),
        value: m.agreement ?? null,
        lo: m.bootstrap_95ci?.lo ?? null,
        hi: m.bootstrap_95ci?.hi ?? null,
      }))
    : [
        {
          label: "Base zero-shot",
          value: evalData?.base?.agreement ?? null,
          lo: evalData?.base?.bootstrap_95ci?.lo ?? null,
          hi: evalData?.base?.bootstrap_95ci?.hi ?? null,
        },
        {
          label: "Fine-tuned LoRA",
          value: evalData?.finetuned?.agreement ?? null,
          lo: evalData?.finetuned?.bootstrap_95ci?.lo ?? null,
          hi: evalData?.finetuned?.bootstrap_95ci?.hi ?? null,
        },
      ];

  return (
    <div className="panel-grid" style={{ marginTop: "1.5rem" }}>
      <div className="panel">
        <h3>Training curve · train loss</h3>
        {history.length ? (
          <svg
            viewBox={`0 0 ${Math.max(history.length * 12, 200)} 120`}
            width="100%"
            height="160"
            role="img"
            aria-label="Judge train loss curve"
          >
            <rect width="100%" height="120" fill="#07090C" />
            {[0.25, 0.5, 0.75].map((f) => (
              <line
                key={f}
                x1={0}
                x2={Math.max(history.length * 12, 200)}
                y1={110 - f * 90}
                y2={110 - f * 90}
                stroke="rgba(230,237,232,.08)"
              />
            ))}
            <polyline
              fill="none"
              stroke="#C8F542"
              strokeWidth={2}
              points={history
                .map((h, i) => {
                  const x = 10 + i * 12;
                  const y = 110 - ((h.train_loss || 0) / maxLoss) * 90;
                  return `${x},${y}`;
                })
                .join(" ")}
            />
            {history
              .filter((h) => h.val_loss != null)
              .map((h) => {
                const i = history.indexOf(h);
                const x = 10 + i * 12;
                const y = 110 - ((h.val_loss || 0) / maxLoss) * 90;
                return (
                  <circle key={h.step} cx={x} cy={y} r={3.2} fill="#5CE1E6" />
                );
              })}
          </svg>
        ) : (
          <p className="label">no history</p>
        )}
        <p className="label" style={{ marginTop: 8 }}>
          nova = train · plasma dots = val · n=
          {train?.train_n ?? "—"} · wall=
          {train?.wall_seconds != null ? `${fmtNum(train.wall_seconds, 0)}s` : "—"}
        </p>
      </div>

      <div className="panel">
        <h3>Held-out MT-Bench agreement</h3>
        <div style={{ display: "grid", gap: "1.25rem", marginTop: "0.5rem" }}>
          {bars.map((b) => (
            <div key={b.label}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  marginBottom: 6,
                }}
              >
                <span>{b.label}</span>
                <span className="hi" style={{ color: "var(--nova)" }}>
                  {fmtPct(b.value, 1)}
                  {b.lo != null && b.hi != null
                    ? `  [${fmtPct(b.lo, 1)}, ${fmtPct(b.hi, 1)}]`
                    : ""}
                </span>
              </div>
              <div className="bar">
                <span
                  style={{
                    transform: `scaleX(${Math.min(1, Math.max(0, b.value ?? 0))})`,
                    background:
                      b.label.startsWith("Fine") ? "var(--nova)" : "var(--plasma)",
                  }}
                />
              </div>
            </div>
          ))}
        </div>
        <p className="label" style={{ marginTop: 12 }}>
          n={evalData?.n_test ?? "—"} · Δ=
          {evalData?.delta_agreement != null
            ? fmtNum(evalData.delta_agreement, 3)
            : "—"}{" "}
          · ft_beats_base={String(evalData?.ft_beats_base ?? "—")}
        </p>
        <table className="metrics-table" style={{ marginTop: 12 }}>
          <thead>
            <tr>
              <th></th>
              <th>agreement</th>
              <th>95% CI</th>
            </tr>
          </thead>
          <tbody>
            {bars.map((b) => (
              <tr key={b.label}>
                <td>{b.label}</td>
                <td className={b.label.startsWith("Fine") ? "hi" : ""}>
                  {fmtPct(b.value, 1)}
                </td>
                <td>
                  {b.lo != null && b.hi != null
                    ? `[${fmtPct(b.lo, 1)}, ${fmtPct(b.hi, 1)}]`
                    : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
