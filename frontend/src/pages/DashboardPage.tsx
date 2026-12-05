import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { DriftPlate } from "../components/DriftPlate";
import {
  EvalDetail,
  EvalIndexItem,
  fmtNum,
  fmtPct,
  loadEval,
  loadIndex,
  shortModel,
} from "../lib/data";

type Props = { onNavigate: (to: string, e?: React.MouseEvent) => void };

export function DashboardPage({ onNavigate }: Props) {
  const { id } = useParams();
  const [index, setIndex] = useState<EvalIndexItem[]>([]);
  const [detail, setDetail] = useState<EvalDetail | null>(null);
  const [missing, setMissing] = useState(false);

  useEffect(() => {
    loadIndex().then((idx) => {
      if (!idx) {
        setMissing(true);
        return;
      }
      setIndex(idx.evals);
    });
  }, []);

  useEffect(() => {
    if (!id) return;
    setDetail(null);
    loadEval(id).then((d) => {
      if (!d) setMissing(true);
      else setDetail(d);
    });
  }, [id]);

  useEffect(() => {
    if (!detail) return;
    const bars = document.querySelectorAll<HTMLElement>(".bar > span");
    bars.forEach((el) => {
      const v = Number(el.dataset.v || 0);
      el.style.transform = "scaleX(0)";
      requestAnimationFrame(() => {
        el.style.transition = "transform .9s cubic-bezier(0.16,1,0.3,1)";
        el.style.transform = `scaleX(${Math.min(1, Math.max(0, v))})`;
      });
    });
  }, [detail]);

  if (missing && !detail) {
    return (
      <div className="missing">
        <p>Committed eval JSON not found for this id.</p>
        <button className="btn" onClick={(e) => onNavigate("/", e)}>
          Back
        </button>
      </div>
    );
  }

  const votes = detail?.decision.votes || {};
  const scores = detail?.decision.scores || {};

  return (
    <div className="dash">
      <aside className="dash-rail">
        <a
          href="/"
          className="brand-mini"
          data-cursor="OPEN"
          onClick={(e) => {
            e.preventDefault();
            onNavigate("/", e);
          }}
        >
          ASTRA
        </a>
        {index.map((e) => (
          <button
            key={e.id}
            className={`rail-item ${e.id === id ? "active" : ""}`}
            data-cursor="OPEN"
            onClick={(ev) => onNavigate(`/eval/${e.id}`, ev)}
          >
            <div className="name">{e.id}</div>
            <div className="label" style={{ marginTop: 4 }}>
              {e.severity}
              {e.is_control ? " · control" : ""}
            </div>
          </button>
        ))}
      </aside>

      <main className="dash-main">
        {!detail ? (
          <p className="label">loading committed JSON…</p>
        ) : (
          <>
            <header className="dash-header">
              <div>
                <p className="label">
                  {detail.suite} · {detail.label}
                  {detail.is_control ? " · CONTROL" : ""}
                </p>
                <h1>{detail.id}</h1>
                <p className="mono" style={{ color: "var(--bone-dim)", fontSize: 13 }}>
                  {shortModel(detail.baseline_model)} →{" "}
                  {shortModel(detail.candidate_model)}
                </p>
                {detail.meta?.setup_description ? (
                  <p style={{ color: "var(--bone-dim)", maxWidth: 60 + "ch" }}>
                    {String(detail.meta.setup_description)}
                  </p>
                ) : null}
              </div>
              <div>
                <div
                  className={`sev ${detail.decision.severity}`}
                  style={{
                    fontFamily: "var(--font-mono)",
                    letterSpacing: "0.14em",
                    textTransform: "uppercase",
                    fontSize: 14,
                    color:
                      detail.decision.severity === "clean"
                        ? "var(--plasma)"
                        : "var(--flare)",
                  }}
                >
                  {detail.decision.severity}
                </div>
                <div className="label" style={{ marginTop: 8 }}>
                  drifted={String(detail.decision.drifted)}
                </div>
              </div>
            </header>

            <div className="kpi-strip">
              <div className="kpi">
                <span className="label">n</span>
                <strong>{detail.n}</strong>
              </div>
              <div className="kpi">
                <span className="label">mmd p</span>
                <strong>{fmtNum(Number(detail.shift.mmd_pvalue), 3)}</strong>
              </div>
              <div className="kpi">
                <span className="label">clf auc</span>
                <strong>{fmtNum(Number(detail.shift.classifier_auc), 3)}</strong>
              </div>
              <div className="kpi">
                <span className="label">mean cos</span>
                <strong>{fmtNum(Number(detail.shift.mean_cosine), 3)}</strong>
              </div>
              <div className="kpi">
                <span className="label">det fail</span>
                <strong>{fmtPct(Number(detail.deterministic.fail_rate))}</strong>
              </div>
              <div className="kpi">
                <span className="label">judge Δ</span>
                <strong>
                  {detail.judge
                    ? fmtNum(Number(detail.judge.mean_delta), 3)
                    : "—"}
                </strong>
              </div>
              <div className="kpi">
                <span className="label">wall</span>
                <strong>{fmtNum(detail.wall_seconds, 1)}s</strong>
              </div>
            </div>

            <div className="panel-grid">
              <div className="panel" style={{ minHeight: 360 }}>
                <h3>Drift plate</h3>
                <div style={{ height: 300 }}>
                  <DriftPlate
                    baseline={detail.drift_plate.baseline}
                    candidate={detail.drift_plate.candidate}
                    interactive
                  />
                </div>
                <p className="label" style={{ marginTop: 8 }}>
                  cyan = baseline · nova = candidate
                </p>
              </div>

              <div className="panel">
                <h3>Signal votes</h3>
                {(
                  [
                    ["shift", "Embedding shift", scores.mmd ? Math.min(1, scores.mmd * 5) : votes.shift ? 1 : 0.05],
                    [
                      "deterministic",
                      "Deterministic",
                      Number(scores.deterministic_fail_rate || 0),
                    ],
                    [
                      "judge",
                      "LLM judge",
                      Math.min(
                        1,
                        Math.abs(Number(scores.judge_mean_delta || 0)) / 1.5
                      ),
                    ],
                  ] as const
                ).map(([key, label, v]) => (
                  <div key={key}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        fontFamily: "var(--font-mono)",
                        fontSize: 12,
                      }}
                    >
                      <span>
                        {label}{" "}
                        <span style={{ color: votes[key] ? "var(--flare)" : "var(--plasma)" }}>
                          {votes[key] ? "FIRE" : "quiet"}
                        </span>
                      </span>
                      <span>{fmtNum(v, 2)}</span>
                    </div>
                    <div className="bar">
                      <span
                        data-v={v}
                        style={{
                          background: votes[key] ? "var(--flare)" : "var(--nova)",
                        }}
                      />
                    </div>
                  </div>
                ))}

                <h3 style={{ marginTop: 24 }}>Reasons</h3>
                <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--bone-dim)" }}>
                  {detail.decision.reasons.map((r) => (
                    <li key={r} style={{ marginBottom: 8 }}>
                      {r}
                    </li>
                  ))}
                </ul>

                <h3 style={{ marginTop: 24 }}>Naive baselines</h3>
                <p className="mono" style={{ fontSize: 12, color: "var(--bone-dim)" }}>
                  exact-match rate{" "}
                  {fmtPct(
                    Number(detail.baselines.exact_match.exact_match_rate)
                  )}{" "}
                  · detected={String(detail.baselines.exact_match.detected)}
                  <br />
                  mean cosine {fmtNum(Number(detail.baselines.cosine_threshold.mean_cosine), 3)}{" "}
                  · detected={String(detail.baselines.cosine_threshold.detected)}
                </p>

                {Object.keys(detail.slices || {}).length > 0 && (
                  <>
                    <h3 style={{ marginTop: 24 }}>Slices</h3>
                    <table className="metrics-table">
                      <thead>
                        <tr>
                          <th>slice</th>
                          <th>p</th>
                          <th>cos</th>
                          <th>regressed</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(detail.slices).map(([name, s]) => (
                          <tr key={name}>
                            <td>{name}</td>
                            <td>{fmtNum(Number(s.mmd_pvalue), 3)}</td>
                            <td>{fmtNum(Number(s.mean_cosine), 3)}</td>
                            <td>{String(s.regressed)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                )}
              </div>
            </div>

            <div className="panel" style={{ marginTop: "1rem" }}>
              <h3>Side-by-side · worst cosine diffs</h3>
              <div className="diff-list">
                {detail.worst_diffs.map((d) => (
                  <article key={String(d.prompt_id)} className="diff-item">
                    <div className="mono" style={{ fontSize: 12, marginBottom: 8 }}>
                      {String(d.prompt_id)} · cos={fmtNum(Number(d.cosine), 3)}
                      {Array.isArray(d.failed_checks) && d.failed_checks.length
                        ? ` · fails=${(d.failed_checks as string[]).join(",")}`
                        : ""}
                    </div>
                    <p style={{ margin: "0 0 8px", color: "var(--bone-dim)" }}>
                      {String(d.question)}
                    </p>
                    <div className="diff-cols">
                      <div>
                        <div className="label">baseline</div>
                        <pre>{String(d.baseline)}</pre>
                      </div>
                      <div>
                        <div className="label">candidate</div>
                        <pre>{String(d.candidate)}</pre>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
