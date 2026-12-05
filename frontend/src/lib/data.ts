/** Load committed eval JSON only. Never invent numbers. */

export type EvalIndexItem = {
  id: string;
  suite: string;
  label: string;
  is_control: boolean;
  severity: string;
  drifted: boolean;
  n: number;
  mmd_pvalue: number;
  mean_cosine: number;
  baseline_model: string;
  candidate_model: string;
  description?: string;
};

export type IndexFile = {
  evals: EvalIndexItem[];
  n: number;
  generated_by: string;
};

export type DriftPoint = { x: number; y: number; id: string };

export type EvalDetail = {
  id: string;
  suite: string;
  label: string;
  is_control: boolean;
  n: number;
  wall_seconds: number;
  baseline_model: string;
  candidate_model: string;
  shift: Record<string, number | boolean>;
  judge: Record<string, unknown> | null;
  deterministic: Record<string, number | boolean>;
  decision: {
    drifted: boolean;
    severity: string;
    votes: Record<string, boolean>;
    reasons: string[];
    scores: Record<string, number>;
  };
  baselines: Record<string, Record<string, number | boolean | string>>;
  slices: Record<string, Record<string, number | boolean>>;
  worst_diffs: Array<Record<string, unknown>>;
  drift_plate: { baseline: DriftPoint[]; candidate: DriftPoint[] };
  meta: Record<string, unknown>;
};

export type BenchmarkSummary = {
  n_regression_setups: number;
  n_controls: number;
  detection_rate: Record<string, number | null>;
  false_alarm_rate: Record<string, number | null>;
  samples_to_detect_mmd: {
    values: Array<number | null>;
    mean: number | null;
    median: number | null;
    detected_within_budget: number;
    missed: number;
  };
  time_to_detect_seconds: {
    values: number[];
    mean: number | null;
    median: number | null;
  };
  judge_calibration: Record<string, unknown> | null;
  per_setup: Array<Record<string, unknown>>;
  caveats: string[];
  scripts: Record<string, string>;
};

export type JudgeTrain = {
  train_n: number;
  val_n: number;
  wall_seconds: number;
  final_val_loss: number;
  history: Array<{
    step: number;
    epoch: number;
    train_loss: number;
    val_loss?: number;
    wall_seconds: number;
  }>;
  base_model: string;
  adapter_path: string;
  device: string;
};

export type JudgeEval = {
  n_test: number;
  delta_agreement?: number;
  delta_vs_baseline?: number;
  ft_beats_base?: boolean;
  selected_beats_baseline?: boolean;
  selected_model?: string;
  models?: Record<
    string,
    {
      agreement: number | null;
      bootstrap_95ci: { mean: number | null; lo: number | null; hi: number | null };
      n_scored?: number;
    }
  >;
  base?: {
    agreement: number | null;
    bootstrap_95ci: { mean: number | null; lo: number | null; hi: number | null };
    n_scored: number;
  };
  finetuned?: {
    agreement: number | null;
    bootstrap_95ci: { mean: number | null; lo: number | null; hi: number | null };
    n_scored: number;
  };
};

export type JudgeBenchmarkCompare = {
  before?: {
    detection_rate: Record<string, number | null>;
    false_alarm_rate: Record<string, number | null>;
  };
  after_pref_ranker?: {
    detection_rate: Record<string, number | null>;
    false_alarm_rate: Record<string, number | null>;
  };
  after_ft_pairwise?: {
    detection_rate: Record<string, number | null>;
    false_alarm_rate: Record<string, number | null>;
  };
  after_base_pairwise?: {
    detection_rate: Record<string, number | null>;
    false_alarm_rate: Record<string, number | null>;
  };
};

async function getJson<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(path);
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export function loadIndex() {
  return getJson<IndexFile>("/data/index.json");
}

export function loadEval(id: string) {
  return getJson<EvalDetail>(`/data/${id}.json`);
}

export function loadBenchmark() {
  return getJson<BenchmarkSummary>("/data/benchmark_summary.json");
}

export function loadJudgeTrain() {
  return getJson<JudgeTrain>("/data/judge_train.json");
}

export function loadJudgeEval() {
  return getJson<JudgeEval>("/data/judge_eval.json");
}

export function loadJudgeBenchmarkCompare() {
  return getJson<JudgeBenchmarkCompare>("/data/judge_benchmark_compare.json");
}

export function fmtPct(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  return `${(x * 100).toFixed(digits)}%`;
}

export function fmtNum(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  return Number(x).toFixed(digits);
}

export function shortModel(m: string): string {
  return m.replace(/^hf:/, "").replace(/^ollama:/, "").split("/").pop() || m;
}
