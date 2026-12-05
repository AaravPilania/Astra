import { useEffect, useRef, useState } from "react";
import { DriftPlate } from "../components/DriftPlate";
import { JudgeCharts } from "../components/JudgeCharts";
import {
  EvalDetail,
  EvalIndexItem,
  BenchmarkSummary,
  JudgeEval,
  JudgeTrain,
  JudgeBenchmarkCompare,
  fmtNum,
  fmtPct,
  loadBenchmark,
  loadEval,
  loadIndex,
  loadJudgeTrain,
  loadJudgeEval,
  loadJudgeBenchmarkCompare,
  shortModel,
} from "../lib/data";

type Props = { onNavigate: (to: string, e?: React.MouseEvent) => void };

const STAGES = [
  {
    title: "Capture",
    body: "SDK or OpenAI-compatible proxy records prompts, responses, latency and cost from any LLM app.",
  },
  {
    title: "Golden suite",
    body: "Pinned public QA, instruction and RAG cases become the fixed sky you regress against.",
  },
  {
    title: "Shift test",
    body: "MMD and a classifier two-sample test on Sentence-Transformer embeddings, with permutation p-values.",
  },
  {
    title: "LLM judge",
    body: "Rubric scores for helpfulness, faithfulness and clarity — calibrated against public judgments.",
  },
  {
    title: "Deterministic",
    body: "JSON validity, format regexes, refusal rate and length ratios catch brittle breaks fast.",
  },
  {
    title: "Alert + diff",
    body: "Votes combine into a severity, with slice regressions and side-by-side worst diffs.",
  },
];

export function LandingPage({ onNavigate }: Props) {
  const [index, setIndex] = useState<EvalIndexItem[] | null>(null);
  const [bench, setBench] = useState<BenchmarkSummary | null>(null);
  const [heroEval, setHeroEval] = useState<EvalDetail | null>(null);
  const [judgeTrain, setJudgeTrain] = useState<JudgeTrain | null>(null);
  const [judgeEval, setJudgeEval] = useState<JudgeEval | null>(null);
  const [judgeCompare, setJudgeCompare] = useState<JudgeBenchmarkCompare | null>(
    null
  );
  const [missing, setMissing] = useState(false);
  const trackRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    Promise.all([
      loadIndex(),
      loadBenchmark(),
      loadJudgeTrain(),
      loadJudgeEval(),
      loadJudgeBenchmarkCompare(),
    ]).then(([idx, b, jt, je, jc]) => {
      if (!idx || !idx.evals.length) {
        setMissing(true);
        return;
      }
      setIndex(idx.evals);
      setBench(b);
      setJudgeTrain(jt);
      setJudgeEval(je);
      setJudgeCompare(jc);
      const hero =
        idx.evals.find((e) => e.drifted && !e.is_control) || idx.evals[0];
      loadEval(hero.id).then(setHeroEval);
    });
  }, []);

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    let raf = 0;
    let x = 0;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) return;
    const loop = () => {
      x += 0.35;
      if (x > el.scrollWidth / 2) x = 0;
      el.style.transform = `translate3d(${-x}px,0,0)`;
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [index]);

  if (missing) {
    return (
      <div className="missing">
        <p className="label">data missing</p>
        <h1 className="display">No committed eval JSON yet.</h1>
        <p>Run scripts/run_seeded_regressions.py then scripts/export_frontend_data.py.</p>
      </div>
    );
  }

  const afterRates =
    judgeCompare?.after_pref_ranker ?? judgeCompare?.after_ft_pairwise;
  const det =
    afterRates?.detection_rate?.astra_combined ??
    bench?.detection_rate?.astra_combined;
  const far =
    afterRates?.false_alarm_rate?.astra_combined ??
    bench?.false_alarm_rate?.astra_combined;
  const nStar = bench?.samples_to_detect_mmd?.median;
  const ttd = bench?.time_to_detect_seconds?.median;
  const nPrompts = index?.reduce((a, e) => a + e.n, 0) ?? 0;
  const judgeAgree =
    (judgeEval?.selected_model &&
      judgeEval.models?.[judgeEval.selected_model]?.agreement) ??
    judgeEval?.finetuned?.agreement ??
    (bench?.judge_calibration?.agreement as number | null | undefined) ??
    null;

  return (
    <div className="landing">
      <section className="hero">
        <div className="hero-plate" aria-hidden>
          {heroEval?.drift_plate ? (
            <DriftPlate
              baseline={heroEval.drift_plate.baseline}
              candidate={heroEval.drift_plate.candidate}
            />
          ) : (
            <div style={{ background: "var(--void)", height: "100%" }} />
          )}
          <div
            style={{
              position: "absolute",
              inset: 0,
              background:
                "linear-gradient(180deg, rgba(7,9,12,.35) 0%, rgba(7,9,12,.82) 55%, #07090C 100%)",
            }}
          />
        </div>
        <div className="hero-content">
          <p className="label">LLM drift · regression detector</p>
          <p className="brand">ASTRA</p>
          <h1>
            Catch the sky when it <em>drifts</em>.
          </h1>
          <p className="hero-support">
            Golden-suite evals with embedding shift tests, a calibrated judge and
            deterministic checks — proven on seeded regressions with real local models.
          </p>
          <div className="hero-cta">
            <button
              className="btn"
              data-cursor="OPEN"
              onClick={(e) =>
                onNavigate(`/eval/${index?.[0]?.id || ""}`, e)
              }
            >
              Open dashboard
            </button>
            <a
              className="btn ghost"
              data-cursor="COPY"
              href="https://github.com/AaravPilania/Astra"
            >
              GitHub
            </a>
          </div>
          <div className="hero-stats">
            <div>
              <span className="label">setups</span>
              <strong>{index?.length ?? "—"}</strong>
            </div>
            <div>
              <span className="label">prompts eval'd</span>
              <strong>{nPrompts || "—"}</strong>
            </div>
            <div>
              <span className="label">detection</span>
              <strong>{fmtPct(det ?? null)}</strong>
            </div>
            <div>
              <span className="label">false alarm</span>
              <strong>{fmtPct(far ?? null)}</strong>
            </div>
          </div>
        </div>
      </section>

      <section className="section" id="method">
        <div className="section-head">
          <div>
            <p className="label">§01 instruments</p>
            <h2>Six stages. One plate.</h2>
          </div>
        </div>
        <div style={{ overflow: "hidden" }}>
          <div className="method-track" ref={trackRef}>
            {[...STAGES, ...STAGES].map((s, i) => (
              <article className="method-card" key={`${s.title}-${i}`}>
                <div className="idx label">{String((i % 6) + 1).padStart(2, "0")}</div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="section" id="benchmark">
        <div className="section-head">
          <div>
            <p className="label">§02 benchmark</p>
            <h2>Seeded regressions, honest rates.</h2>
          </div>
          <p className="label">from benchmark_summary.json</p>
        </div>
        {bench ? (
          <>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Detector</th>
                  <th>Detection rate</th>
                  <th>False-alarm rate</th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ["astra_combined", "Astra combined"],
                    ["shift_mmd_or_clf", "Shift (MMD / clf)"],
                    ["deterministic", "Deterministic"],
                    ["judge", "LLM judge"],
                    ["exact_match_baseline", "Exact-match baseline"],
                    ["cosine_threshold_baseline", "Cosine threshold"],
                  ] as const
                ).map(([key, name]) => (
                  <tr key={key}>
                    <td className={key === "astra_combined" ? "hi" : ""}>{name}</td>
                    <td className={key === "astra_combined" ? "hi" : ""}>
                      {fmtPct(bench.detection_rate[key])}
                    </td>
                    <td>{fmtPct(bench.false_alarm_rate[key])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="hero-stats" style={{ marginTop: "2rem" }}>
              <div>
                <span className="label">median samples to detect (MMD)</span>
                <strong>{nStar ?? "—"}</strong>
              </div>
              <div>
                <span className="label">median time to detect</span>
                <strong>{ttd != null ? `${fmtNum(ttd, 1)}s` : "—"}</strong>
              </div>
              <div>
                <span className="label">judge agreement (held-out)</span>
                <strong>{fmtPct(judgeAgree)}</strong>
              </div>
            </div>
            {afterRates ? (
              <div style={{ marginTop: "2rem" }}>
                <p className="label">before → after pref ranker</p>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th></th>
                      <th>detection</th>
                      <th>false alarm</th>
                      <th>judge-only det</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Before (rubric 0.5B)</td>
                      <td>
                        {fmtPct(judgeCompare?.before?.detection_rate?.astra_combined)}
                      </td>
                      <td>
                        {fmtPct(judgeCompare?.before?.false_alarm_rate?.astra_combined)}
                      </td>
                      <td>{fmtPct(judgeCompare?.before?.detection_rate?.judge)}</td>
                    </tr>
                    <tr>
                      <td className="hi">After (MiniLM pref ranker)</td>
                      <td className="hi">
                        {fmtPct(afterRates.detection_rate?.astra_combined)}
                      </td>
                      <td>
                        {fmtPct(afterRates.false_alarm_rate?.astra_combined)}
                      </td>
                      <td className="hi">
                        {fmtPct(afterRates.detection_rate?.judge)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            ) : null}
          </>
        ) : (
          <p className="missing">benchmark_summary.json not exported yet.</p>
        )}
      </section>

      <section className="section" id="judge">
        <div className="section-head">
          <div>
            <p className="label">§02b preference judge</p>
            <h2>Held-out MT-Bench agreement.</h2>
          </div>
          <p className="label">judge_eval.json · pref ranker vs baseline</p>
        </div>
        <JudgeCharts train={judgeTrain} evalData={judgeEval} />
      </section>

      <section className="section" id="field">
        <div className="section-head">
          <div>
            <p className="label">§03 field plates</p>
            <h2>Real setups on local models.</h2>
          </div>
        </div>
        <div className="setup-rows">
          <div className="setup-row" style={{ cursor: "default", opacity: 0.6 }}>
            <span className="label">setup</span>
            <span className="label">models</span>
            <span className="label">label</span>
            <span className="label">mmd p</span>
            <span className="label">severity</span>
          </div>
          {(index || []).map((e) => (
            <div
              key={e.id}
              className="setup-row"
              data-cursor="OPEN"
              onClick={(ev) => onNavigate(`/eval/${e.id}`, ev)}
            >
              <div>
                <div className="mono" style={{ fontSize: 13 }}>
                  {e.id}
                </div>
                <div className="label" style={{ marginTop: 4 }}>
                  {e.suite} · n={e.n}
                </div>
              </div>
              <div className="mono" style={{ fontSize: 12, color: "var(--bone-dim)" }}>
                {shortModel(e.baseline_model)}
                <br />→ {shortModel(e.candidate_model)}
              </div>
              <div className="mono" style={{ fontSize: 12 }}>
                {e.label}
                {e.is_control ? " · control" : ""}
              </div>
              <div className="mono">{fmtNum(e.mmd_pvalue, 3)}</div>
              <div className={`sev ${e.severity}`}>{e.severity}</div>
            </div>
          ))}
        </div>
      </section>

      <section className="section limits" id="limits">
        <div className="section-head">
          <div>
            <p className="label">§04 limits</p>
            <h2>What we will not claim.</h2>
          </div>
        </div>
        {(bench?.caveats || [
          "Numbers only appear after scripts/export_frontend_data.py copies real eval JSON.",
        ]).map((c) => (
          <p key={c}>— {c}</p>
        ))}
      </section>

      <footer className="footer">
        <p className="label">reproduce everything</p>
        <pre>{`python scripts/build_golden_suites.py
python scripts/calibrate_judge.py
python scripts/run_seeded_regressions.py
python scripts/run_benchmark.py
python scripts/export_frontend_data.py
cd frontend && npm ci && npm run build
pytest -q`}</pre>
      </footer>
    </div>
  );
}
