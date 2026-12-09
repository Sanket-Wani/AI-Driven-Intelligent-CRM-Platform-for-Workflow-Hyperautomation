"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Database,
  Download,
  FlaskConical,
  Play,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch } from "@/lib/api";
import { TooltipInfo } from "@/components/TooltipInfo";

interface DatasetInfo {
  id: string;
  name: string;
  label: string;
  records: number;
  original_features: number;
  encoded_features: number;
  target_column: string;
  positive_rate_pct: number;
  distribution?: Array<{ sentiment: string; count: number; percentage: number }>;
  download_url: string;
  columns: string[];
  preview: Array<Record<string, unknown>>;
}

interface DecisionOutput {
  decision: string;
  sentiment_available: boolean;
  measured_correlation: number;
  baseline_auc: number;
  enhanced_auc: number;
  auc_improvement: number;
  p_value: number;
  bonferroni_threshold: number;
  break_even_threshold: number;
  is_statistically_significant: boolean;
  rule_triggered: string;
  reason: string;
}

interface CorrelationResult {
  target_correlation: number;
  baseline_auc_mean: number;
  baseline_auc_std: number;
  enhanced_auc_mean: number;
  enhanced_auc_std: number;
  delta_auc: number;
  measured_pearson_r: number;
  t_statistic: number;
  p_value: number;
  bonferroni_threshold: number;
  is_significant: boolean;
  hypothesis_context?: string;
  fold_comparison: Array<{ fold: number; baseline_auc: number; enhanced_auc: number; diff: number }>;
  decision_framework: DecisionOutput;
}

interface CorrelationSweepResult {
  bonferroni_threshold: number;
  baseline_auc_mean: number;
  results: CorrelationResult[];
  generated_at: string;
}

interface RandomControlResult {
  baseline_auc_mean: number;
  enhanced_auc_mean: number;
  delta_auc: number;
  measured_pearson_r: number;
  t_statistic: number;
  p_value: number;
  bonferroni_threshold: number;
  is_significant: boolean;
  control_passed: boolean;
  interpretation: string;
  fold_comparison: Array<{ fold: number; baseline_auc: number; enhanced_auc: number; diff: number }>;
}

interface AblationResult {
  sentiment_correlation_used: number;
  results: Array<{
    configuration: string;
    feature_count: number;
    auc_roc_mean: number;
    auc_roc_std: number;
    delta_vs_full: number;
    precision_mean: number;
    recall_mean: number;
    f1_mean: number;
  }>;
}

interface PaperReference {
  label: string;
  baseline_models: Array<{ model: string; auc_roc: number; std: number }>;
  sentiment_sensitivity: Array<{ r: number; finding: string; reported_auc: number | null; significant: boolean }>;
  key_findings: {
    baseline_xgboost_auc: number;
    xgboost_sentiment_r020_auc: number;
    break_even_threshold: number;
    bonferroni_significance_level: number;
  };
}

interface ResearchStateResponse {
  config: {
    correlation_levels: number[];
    bonferroni_alpha: number;
    break_even_correlation: number;
  };
  latest_single: CorrelationResult | null;
  latest_sweep: CorrelationSweepResult | null;
  latest_random_control: RandomControlResult | null;
  latest_ablation: AblationResult | null;
  paper_reference: PaperReference;
}

const TABS = [
  { id: "correlation", label: "Correlation Sensitivity" },
  { id: "decision", label: "Build-vs-Skip Decision" },
  { id: "random", label: "Random Feature Control" },
  { id: "ablation", label: "Feature Ablation Study" },
  { id: "datasets", label: "Datasets (DS-1 / DS-2 / DS-3)" },
  { id: "paper", label: "Paper Reference Results" },
] as const;

export default function ResearchPage() {
  const [activeTab, setActiveTab] = useState<(typeof TABS)[number]["id"]>("correlation");
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<string>("ds1");
  const [state, setState] = useState<ResearchStateResponse | null>(null);

  const [selectedR, setSelectedR] = useState<number>(0.2);
  const [singleResult, setSingleResult] = useState<CorrelationResult | null>(null);
  const [sweepResult, setSweepResult] = useState<CorrelationSweepResult | null>(null);
  const [randomResult, setRandomResult] = useState<RandomControlResult | null>(null);
  const [ablationResult, setAblationResult] = useState<AblationResult | null>(null);

  const [sentimentAvailable, setSentimentAvailable] = useState<boolean>(true);
  const [decisionResult, setDecisionResult] = useState<DecisionOutput | null>(null);

  const [busyJob, setBusyJob] = useState<string | null>(null);
  const [progressText, setProgressText] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const loadResearch = useCallback(async () => {
    setError(null);
    try {
      const [dsRes, stRes] = await Promise.all([
        apiFetch<{ datasets: DatasetInfo[] }>("/api/research/datasets"),
        apiFetch<ResearchStateResponse>("/api/research/state"),
      ]);
      setDatasets(dsRes.datasets);
      setState(stRes);
      if (stRes.latest_single) {
        setSingleResult(stRes.latest_single);
        setDecisionResult(stRes.latest_single.decision_framework);
      }
      if (stRes.latest_sweep) setSweepResult(stRes.latest_sweep);
      if (stRes.latest_random_control) setRandomResult(stRes.latest_random_control);
      if (stRes.latest_ablation) setAblationResult(stRes.latest_ablation);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load research workbench");
    }
  }, []);

  useEffect(() => {
    loadResearch();
    const onDemoUpdated = () => loadResearch();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadResearch]);

  const handleRunSingle = async () => {
    setBusyJob("single");
    setProgressText(`Running 5-Fold CV Baseline vs Sentiment (r = ${selectedR.toFixed(2)})...`);
    setError(null);
    try {
      const res = await apiFetch<CorrelationResult>("/api/research/correlation/run", {
        method: "POST",
        body: JSON.stringify({ correlation: selectedR }),
      });
      setSingleResult(res);
      setDecisionResult(res.decision_framework);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Experiment failed");
    } finally {
      setBusyJob(null);
      setProgressText("");
    }
  };

  const handleRunAll7 = async () => {
    setBusyJob("sweep");
    setProgressText("Executing all 7 correlation levels (r = 0.00 to 0.50) across Stratified 5-Fold CV...");
    setError(null);
    try {
      const res = await apiFetch<CorrelationSweepResult>("/api/research/correlation/run-all", {
        method: "POST",
      });
      setSweepResult(res);
      const match = res.results.find((r) => Math.abs(r.target_correlation - selectedR) < 0.001) || res.results[4];
      if (match) {
        setSingleResult(match);
        setDecisionResult(match.decision_framework);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Correlation sweep failed");
    } finally {
      setBusyJob(null);
      setProgressText("");
    }
  };

  const handleRunRandomControl = async () => {
    setBusyJob("random");
    setProgressText("Running Gaussian Random Feature N(0,1) negative control...");
    setError(null);
    try {
      const res = await apiFetch<RandomControlResult>("/api/research/random-control/run", {
        method: "POST",
      });
      setRandomResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Random control failed");
    } finally {
      setBusyJob(null);
      setProgressText("");
    }
  };

  const handleRunAblation = async () => {
    setBusyJob("ablation");
    setProgressText("Evaluating 5 Feature Group Ablation configurations across 5-Fold CV...");
    setError(null);
    try {
      const res = await apiFetch<AblationResult>("/api/research/ablation/run", {
        method: "POST",
      });
      setAblationResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ablation study failed");
    } finally {
      setBusyJob(null);
      setProgressText("");
    }
  };

  const handleEvaluateDecision = async (avail: boolean, sourceRun?: CorrelationResult | null) => {
    setSentimentAvailable(avail);
    setBusyJob("decision");
    try {
      const body = sourceRun
        ? {
            sentiment_available: avail,
            correlation: sourceRun.measured_pearson_r,
            baseline_auc: sourceRun.baseline_auc_mean,
            enhanced_auc: sourceRun.enhanced_auc_mean,
            p_value: sourceRun.p_value,
          }
        : { sentiment_available: avail };
      const res = await apiFetch<DecisionOutput>("/api/research/decision/evaluate", {
        method: "POST",
        body: JSON.stringify(body),
      });
      setDecisionResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Decision evaluation failed");
    } finally {
      setBusyJob(null);
    }
  };

  const levels = state?.config.correlation_levels || [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5];
  const sweepChartData = (sweepResult?.results || []).map((row) => ({
    rLabel: row.target_correlation.toFixed(2),
    r: row.target_correlation,
    baseline: row.baseline_auc_mean,
    enhanced: row.enhanced_auc_mean,
    isSignificant: row.is_significant,
  }));

  const selectedDataset = datasets.find((d) => d.id === selectedDsId) || datasets[0];

  return (
    <div className="space-y-6">
      {/* Hypothesis & Methodology Header */}
      <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <FlaskConical className="w-4 h-4 text-blue-600" /> Controlled Correlation Sensitivity Framework
            </h2>
            <p className="text-xs text-slate-500">
              Live local execution using XGBoost (`n_estimators=200, max_depth=6, lr=0.1`), Stratified 5-Fold CV, Paired
              t-test, and Bonferroni correction (`alpha&apos; = 0.05 / 7 = 0.0071`).
            </p>
          </div>
          <span className="px-2.5 py-1 rounded bg-blue-50 border border-blue-200 text-blue-700 text-[11px] font-medium">
            Computed Live Demo Results
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs pt-1">
          <div className="p-3 rounded bg-slate-50 border border-slate-200">
            <span className="font-semibold text-slate-900">H1 — Null Hypothesis:</span>{" "}
            <span className="text-slate-600">
              When conversational sentiment is uncorrelated with conversion (r = 0.00), it yields no meaningful predictive
              improvement.
            </span>
          </div>
          <div className="p-3 rounded bg-slate-50 border border-slate-200">
            <span className="font-semibold text-slate-900">H2 — Correlation Threshold Hypothesis:</span>{" "}
            <span className="text-slate-600">
              Sentiment integration provides statistically significant improvement once correlation reaches threshold r ≥
              0.05 and satisfies Bonferroni significance (p &lt; 0.0071).
            </span>
          </div>
        </div>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-200 pb-2">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setActiveTab(t.id)}
            className={`px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
              activeTab === t.id
                ? "bg-blue-600 text-white border-blue-600"
                : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {busyJob && (
        <div className="p-3 rounded-md bg-blue-50 border border-blue-200 text-xs text-blue-800 flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-blue-600 animate-ping" />
          <span>{progressText}</span>
        </div>
      )}

      {error && <div className="p-3 rounded bg-rose-50 border border-rose-200 text-xs text-rose-700">{error}</div>}

      {/* TAB 1: CORRELATION SENSITIVITY */}
      {activeTab === "correlation" && (
        <div className="space-y-6">
          {/* Interactive Controls */}
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900 flex items-center">
                  Select Target Pearson Correlation (r)
                  <TooltipInfo term="Pearson correlation" />
                </h3>
                <p className="text-xs text-slate-500">
                  Evaluates an experimental synthetic sentiment probe calibrated to correlation r against the static-feature
                  XGBoost baseline.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleRunSingle}
                  disabled={busyJob !== null}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" /> Run Experiment (r = {selectedR.toFixed(2)})
                </button>
                <button
                  type="button"
                  onClick={handleRunAll7}
                  disabled={busyJob !== null}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" /> Run All 7 Levels (0.00 → 0.50)
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              {levels.map((rVal) => (
                <button
                  key={rVal}
                  type="button"
                  onClick={() => {
                    setSelectedR(rVal);
                    const match = sweepResult?.results.find((row) => Math.abs(row.target_correlation - rVal) < 0.001);
                    if (match) {
                      setSingleResult(match);
                      setDecisionResult(match.decision_framework);
                    }
                  }}
                  className={`px-3 py-1.5 rounded-md font-mono text-xs border ${
                    Math.abs(selectedR - rVal) < 0.001
                      ? "bg-blue-50 border-blue-500 text-blue-700 font-semibold"
                      : "bg-white border-slate-200 text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  r = {rVal.toFixed(2)}
                </button>
              ))}
            </div>
          </div>

          {/* Single Correlation Metrics Readout */}
          {singleResult ? (
            <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-sm font-semibold text-slate-900">
                    Experiment Result: Target r = {singleResult.target_correlation.toFixed(2)}
                  </h4>
                  <p className="text-xs text-slate-500">{singleResult.hypothesis_context}</p>
                </div>
                <span
                  className={`px-2.5 py-1 rounded border text-xs font-medium ${
                    singleResult.is_significant
                      ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                      : "bg-slate-100 text-slate-700 border-slate-200"
                  }`}
                >
                  {singleResult.is_significant
                    ? "Statistically Significant (p < 0.0071)"
                    : "Not Significant (p ≥ 0.0071)"}
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500">Baseline AUC-ROC</div>
                  <div className="mt-1 text-base font-mono font-semibold text-slate-900">
                    {singleResult.baseline_auc_mean.toFixed(5)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500">+Sentiment AUC-ROC</div>
                  <div className="mt-1 text-base font-mono font-semibold text-blue-700">
                    {singleResult.enhanced_auc_mean.toFixed(5)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500">Difference (Δ AUC)</div>
                  <div className="mt-1 text-base font-mono font-semibold text-slate-900">
                    {singleResult.delta_auc >= 0 ? "+" : ""}
                    {singleResult.delta_auc.toFixed(5)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500">Measured Pearson r</div>
                  <div className="mt-1 text-base font-mono font-semibold text-slate-900">
                    {singleResult.measured_pearson_r.toFixed(4)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500 flex items-center">
                    Paired t-test p-value <TooltipInfo term="p-value" />
                  </div>
                  <div className="mt-1 text-base font-mono font-semibold text-slate-900">
                    {singleResult.p_value.toFixed(6)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50/70">
                  <div className="text-slate-500 flex items-center">
                    Bonferroni α&apos; <TooltipInfo term="Bonferroni correction" />
                  </div>
                  <div className="mt-1 text-base font-mono font-semibold text-slate-900">
                    {singleResult.bonferroni_threshold}
                  </div>
                </div>
              </div>

              {/* Fold-level table */}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 pr-4 font-medium">CV Fold</th>
                      <th className="py-1.5 pr-4 font-medium">Baseline AUC</th>
                      <th className="py-1.5 pr-4 font-medium">+Sentiment AUC</th>
                      <th className="py-1.5 font-medium">Fold Δ AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {singleResult.fold_comparison.map((f) => (
                      <tr key={f.fold}>
                        <td className="py-1.5 pr-4">Fold {f.fold}</td>
                        <td className="py-1.5 pr-4">{f.baseline_auc.toFixed(5)}</td>
                        <td className="py-1.5 pr-4 text-blue-700">{f.enhanced_auc.toFixed(5)}</td>
                        <td className={`py-1.5 ${f.diff > 0 ? "text-emerald-700" : "text-slate-500"}`}>
                          {f.diff >= 0 ? "+" : ""}
                          {f.diff.toFixed(5)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">
              Click <strong>Run Experiment</strong> or <strong>Run All 7 Levels</strong> above to execute the live 5-Fold
              CV pipeline and inspect statistical validation results.
            </div>
          )}

          {/* Sensitivity Curve Across 7 Levels */}
          {sweepResult && (
            <div className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
              <div>
                <h4 className="text-sm font-semibold text-slate-900">
                  Correlation Sensitivity Curve (All 7 Correlation Levels)
                </h4>
                <p className="text-xs text-slate-500">
                  Green filled markers indicate statistically significant gains (p &lt; 0.0071). Dashed line marks r = 0.05
                  break-even reference.
                </p>
              </div>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={sweepChartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="rLabel" tick={{ fontSize: 11, fill: "#334155" }} />
                    <YAxis
                      domain={["auto", "auto"]}
                      tickFormatter={(v) => Number(v).toFixed(3)}
                      tick={{ fontSize: 11, fill: "#64748B" }}
                    />
                    <Tooltip
                      formatter={(val: number) => Number(val).toFixed(5)}
                      contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <ReferenceLine
                      x="0.05"
                      stroke="#D97706"
                      strokeDasharray="4 4"
                      label={{ value: "r = 0.05 Threshold", position: "top", fontSize: 10, fill: "#B45309" }}
                    />
                    <Line
                      type="monotone"
                      dataKey="baseline"
                      name="Baseline XGBoost"
                      stroke="#64748B"
                      strokeWidth={2}
                      strokeDasharray="5 5"
                      dot={{ r: 3 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="enhanced"
                      name="XGBoost + Sentiment"
                      stroke="#2563EB"
                      strokeWidth={2.5}
                      dot={(props: { cx?: number; cy?: number; payload?: { isSignificant: boolean }; index?: number }) => {
                        const { cx = 0, cy = 0, payload, index = 0 } = props;
                        const sig = payload?.isSignificant;
                        return (
                          <circle
                            key={index}
                            cx={cx}
                            cy={cy}
                            r={sig ? 6 : 4}
                            fill={sig ? "#059669" : "#FFFFFF"}
                            stroke={sig ? "#047857" : "#2563EB"}
                            strokeWidth={2}
                          />
                        );
                      }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Target r</th>
                      <th className="py-2 pr-3 font-medium">Measured r</th>
                      <th className="py-2 pr-3 font-medium">Baseline AUC</th>
                      <th className="py-2 pr-3 font-medium">+Sentiment AUC</th>
                      <th className="py-2 pr-3 font-medium">Δ AUC</th>
                      <th className="py-2 pr-3 font-medium">p-value</th>
                      <th className="py-2 pr-3 font-medium">Significant (&lt;0.0071)</th>
                      <th className="py-2 font-medium">Decision</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {sweepResult.results.map((row) => (
                      <tr key={row.target_correlation} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-mono font-semibold">{row.target_correlation.toFixed(2)}</td>
                        <td className="py-2 pr-3 font-mono">{row.measured_pearson_r.toFixed(4)}</td>
                        <td className="py-2 pr-3 font-mono">{row.baseline_auc_mean.toFixed(5)}</td>
                        <td className="py-2 pr-3 font-mono text-blue-700 font-medium">{row.enhanced_auc_mean.toFixed(5)}</td>
                        <td className="py-2 pr-3 font-mono">
                          {row.delta_auc >= 0 ? "+" : ""}
                          {row.delta_auc.toFixed(5)}
                        </td>
                        <td className="py-2 pr-3 font-mono">{row.p_value.toFixed(6)}</td>
                        <td className="py-2 pr-3">
                          {row.is_significant ? (
                            <span className="text-emerald-700 font-medium">Yes</span>
                          ) : (
                            <span className="text-slate-500">No</span>
                          )}
                        </td>
                        <td className="py-2">
                          <span
                            className={`px-2 py-0.5 rounded border text-[10px] font-semibold ${
                              row.decision_framework.decision.startsWith("BUILD")
                                ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                                : "bg-slate-100 text-slate-700 border-slate-200"
                            }`}
                          >
                            {row.decision_framework.decision}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: BUILD-VS-SKIP DECISION FRAMEWORK */}
      {activeTab === "decision" && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Build-versus-Skip Sentiment Pipeline Decision Gate</h3>
                <p className="text-xs text-slate-500">
                  Evaluates whether conversational sentiment extraction is justified using computed CV metrics and Bonferroni
                  criteria (never hardcoded).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => handleEvaluateDecision(!sentimentAvailable, singleResult)}
                  className="px-3 py-1.5 rounded border border-slate-200 bg-slate-50 hover:bg-slate-100 font-medium"
                >
                  Sentiment Available: <strong>{sentimentAvailable ? "Yes" : "No (Rule 1 Test)"}</strong>
                </button>
                <button
                  type="button"
                  onClick={() => handleEvaluateDecision(true, singleResult)}
                  disabled={busyJob !== null}
                  className="px-3 py-1.5 rounded bg-blue-600 text-white font-medium hover:bg-blue-700 disabled:opacity-50"
                >
                  Re-evaluate from Active Run
                </button>
              </div>
            </div>

            {sweepResult && (
              <div className="flex flex-wrap items-center gap-1.5 text-xs pt-2 border-t border-slate-100">
                <span className="text-slate-500 mr-1">Evaluate from Sweep Level:</span>
                {sweepResult.results.map((rRow) => (
                  <button
                    key={rRow.target_correlation}
                    type="button"
                    onClick={() => {
                      setSingleResult(rRow);
                      handleEvaluateDecision(true, rRow);
                    }}
                    className="px-2.5 py-1 rounded border border-slate-200 font-mono hover:border-blue-400"
                  >
                    r={rRow.target_correlation.toFixed(2)}
                  </button>
                ))}
              </div>
            )}
          </div>

          {decisionResult ? (
            <div
              className={`border-2 rounded-md p-6 space-y-4 ${
                decisionResult.decision.startsWith("BUILD")
                  ? "bg-emerald-50/60 border-emerald-400"
                  : "bg-slate-50 border-slate-300"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  {decisionResult.decision.startsWith("BUILD") ? (
                    <CheckCircle2 className="w-7 h-7 text-emerald-600" />
                  ) : (
                    <XCircle className="w-7 h-7 text-slate-600" />
                  )}
                  <div>
                    <div className="text-[11px] uppercase tracking-wider font-semibold text-slate-500">
                      Automated Recommendation ({decisionResult.rule_triggered})
                    </div>
                    <div className="text-xl font-bold text-slate-900">{decisionResult.decision}</div>
                  </div>
                </div>
                <span className="px-3 py-1 rounded-full bg-white border border-slate-200 text-xs font-mono">
                  α&apos; = {decisionResult.bonferroni_threshold} · Break-even r = {decisionResult.break_even_threshold}
                </span>
              </div>

              <p className="text-xs text-slate-700 leading-relaxed bg-white p-3.5 rounded border border-slate-200">
                <strong>Decision Rationale:</strong> {decisionResult.reason}
              </p>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
                <div className="bg-white p-3 rounded border border-slate-200">
                  <div className="text-slate-500">Measured Correlation</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{decisionResult.measured_correlation.toFixed(4)}</div>
                </div>
                <div className="bg-white p-3 rounded border border-slate-200">
                  <div className="text-slate-500">Baseline AUC</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{decisionResult.baseline_auc.toFixed(5)}</div>
                </div>
                <div className="bg-white p-3 rounded border border-slate-200">
                  <div className="text-slate-500">Enhanced AUC</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{decisionResult.enhanced_auc.toFixed(5)}</div>
                </div>
                <div className="bg-white p-3 rounded border border-slate-200">
                  <div className="text-slate-500">AUC Improvement</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">
                    {decisionResult.auc_improvement >= 0 ? "+" : ""}
                    {decisionResult.auc_improvement.toFixed(5)}
                  </div>
                </div>
                <div className="bg-white p-3 rounded border border-slate-200">
                  <div className="text-slate-500">p-value</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{decisionResult.p_value.toFixed(6)}</div>
                </div>
              </div>
            </div>
          ) : (
            <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">
              Run a correlation sensitivity experiment first (or click &ldquo;Re-evaluate from Active Run&rdquo;) to generate a
              live Build-versus-Skip decision.
            </div>
          )}
        </div>
      )}

      {/* TAB 3: RANDOM FEATURE CONTROL */}
      {activeTab === "random" && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-md p-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4 text-blue-600" /> Negative Control: Gaussian Random Feature R ~ N(0, 1)
              </h3>
              <p className="text-xs text-slate-500">
                Verifies experimental integrity by adding an independent standard normal random variable R to XGBoost.
              </p>
            </div>
            <button
              type="button"
              onClick={handleRunRandomControl}
              disabled={busyJob !== null}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" /> Run Random Feature Control
            </button>
          </div>

          {randomResult ? (
            <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-900">Negative Control Verdict</span>
                <span
                  className={`px-2.5 py-1 rounded border text-xs font-medium ${
                    randomResult.control_passed
                      ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                      : "bg-rose-50 text-rose-800 border-rose-200"
                  }`}
                >
                  {randomResult.control_passed ? "PASSED — No Spurious Gain" : "Unexpected Significance"}
                </span>
              </div>
              <p className="text-xs text-slate-600">{randomResult.interpretation}</p>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
                <div className="p-3 rounded border border-slate-200 bg-slate-50">
                  <div className="text-slate-500">Baseline AUC</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{randomResult.baseline_auc_mean.toFixed(5)}</div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50">
                  <div className="text-slate-500">+Random N(0,1) AUC</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{randomResult.enhanced_auc_mean.toFixed(5)}</div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50">
                  <div className="text-slate-500">Δ AUC</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">
                    {randomResult.delta_auc >= 0 ? "+" : ""}
                    {randomResult.delta_auc.toFixed(5)}
                  </div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50">
                  <div className="text-slate-500">Measured r(R, y)</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{randomResult.measured_pearson_r.toFixed(5)}</div>
                </div>
                <div className="p-3 rounded border border-slate-200 bg-slate-50">
                  <div className="text-slate-500">p-value (&lt; 0.0071?)</div>
                  <div className="font-mono font-semibold text-sm mt-0.5">{randomResult.p_value.toFixed(6)}</div>
                </div>
              </div>
            </div>
          ) : (
            <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">
              Click <strong>Run Random Feature Control</strong> above to verify that an unrelated N(0,1) feature produces no
              meaningful improvement.
            </div>
          )}
        </div>
      )}

      {/* TAB 4: FEATURE GROUP ABLATION STUDY */}
      {activeTab === "ablation" && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-md p-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 flex items-center">
                Feature Group Ablation Study
                <TooltipInfo term="Feature ablation" />
              </h3>
              <p className="text-xs text-slate-500">
                Measures XGBoost 5-Fold CV AUC-ROC contribution across Full System, Without Sentiment, Without Behavioral,
                Without Communication, and Firmographic Only.
              </p>
            </div>
            <button
              type="button"
              onClick={handleRunAblation}
              disabled={busyJob !== null}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" /> Run Feature Ablation Study
            </button>
          </div>

          {ablationResult ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-white border border-slate-200 rounded-md p-5">
                <h4 className="text-sm font-semibold text-slate-900 mb-3">Ablation AUC-ROC Comparison</h4>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={ablationResult.results}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                      <XAxis type="number" domain={[0.7, 1.0]} tick={{ fontSize: 11, fill: "#64748B" }} />
                      <YAxis type="category" dataKey="configuration" width={180} tick={{ fontSize: 11, fill: "#334155" }} />
                      <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                      <Bar dataKey="auc_roc_mean" name="AUC-ROC" fill="#2563EB" radius={[0, 3, 3, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-md p-5 overflow-x-auto">
                <h4 className="text-sm font-semibold text-slate-900 mb-3">Ablation Table</h4>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Configuration</th>
                      <th className="py-2 pr-3 font-medium text-right">Cols</th>
                      <th className="py-2 pr-3 font-medium text-right">AUC-ROC</th>
                      <th className="py-2 font-medium text-right">Δ vs Full</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {ablationResult.results.map((r) => (
                      <tr key={r.configuration}>
                        <td className="py-2 pr-3 font-medium text-slate-800">{r.configuration}</td>
                        <td className="py-2 pr-3 text-right font-mono">{r.feature_count}</td>
                        <td className="py-2 pr-3 text-right font-mono font-semibold text-blue-700">
                          {r.auc_roc_mean.toFixed(5)}
                        </td>
                        <td className="py-2 text-right font-mono text-rose-700">{r.delta_vs_full.toFixed(5)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">
              Click <strong>Run Feature Ablation Study</strong> above to evaluate all 5 feature-group configurations.
            </div>
          )}
        </div>
      )}

      {/* TAB 5: DATASETS (DS-1, DS-2, DS-3) */}
      {activeTab === "datasets" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {datasets.map((ds) => (
              <div
                key={ds.id}
                onClick={() => setSelectedDsId(ds.id)}
                className={`cursor-pointer bg-white border rounded-md p-4 transition-colors ${
                  selectedDsId === ds.id ? "border-blue-600 ring-1 ring-blue-600" : "border-slate-200 hover:border-slate-300"
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                    <Database className="w-4 h-4 text-blue-600" /> {ds.name}
                  </span>
                </div>
                <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 my-2">
                  {ds.label}
                </p>
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-600 mt-2">
                  <div>
                    Records: <strong className="font-mono text-slate-900">{ds.records.toLocaleString()}</strong>
                  </div>
                  <div>
                    Orig Features: <strong className="font-mono text-slate-900">{ds.original_features}</strong>
                  </div>
                  <div>
                    Encoded: <strong className="font-mono text-slate-900">{ds.encoded_features}</strong>
                  </div>
                  <div>
                    Positive Rate: <strong className="font-mono text-slate-900">{ds.positive_rate_pct}%</strong>
                  </div>
                </div>
                <div className="mt-3 pt-2 border-t border-slate-100 flex justify-between items-center text-xs">
                  <span className="text-blue-600 font-medium">Preview Below</span>
                  <a
                    href={ds.download_url}
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 font-medium"
                  >
                    <Download className="w-3 h-3" /> CSV
                  </a>
                </div>
              </div>
            ))}
          </div>

          {selectedDataset && (
            <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="text-sm font-semibold text-slate-900">
                    Sample Preview: {selectedDataset.name} (First 15 Rows)
                  </h4>
                  <p className="text-xs text-slate-500">{selectedDataset.label}</p>
                </div>
                <a
                  href={selectedDataset.download_url}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-700"
                >
                  <Download className="w-3.5 h-3.5" /> Download Full CSV
                </a>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-[11px]">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      {selectedDataset.columns.map((c) => (
                        <th key={c} className="py-2 px-2.5 font-medium whitespace-nowrap">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {selectedDataset.preview.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-50">
                        {selectedDataset.columns.map((c) => (
                          <td key={c} className="py-1.5 px-2.5 whitespace-nowrap font-mono text-slate-700">
                            {String(row[c] ?? "")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 6: PAPER REFERENCE RESULTS (CLEARLY SEPARATED) */}
      {activeTab === "paper" && state?.paper_reference && (
        <div className="space-y-6">
          <div className="bg-amber-50 border border-amber-300 rounded-md p-4 flex items-start gap-2.5 text-xs text-amber-900">
            <AlertCircle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
            <div>
              <strong>Paper Reference Results (Published Values — Not Live Experimental Outputs):</strong>{" "}
              {state.paper_reference.label}. These benchmark figures are presented strictly for academic comparison against
              the locally computed demo experiments in the other tabs.
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-slate-500">Paper Baseline XGBoost AUC</div>
              <div className="text-2xl font-mono font-semibold text-slate-900 mt-1">
                {state.paper_reference.key_findings.baseline_xgboost_auc}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-slate-500">Paper XGBoost + Sentiment (r=0.20)</div>
              <div className="text-2xl font-mono font-semibold text-blue-700 mt-1">
                {state.paper_reference.key_findings.xgboost_sentiment_r020_auc}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-slate-500">Paper Break-Even Threshold</div>
              <div className="text-2xl font-mono font-semibold text-slate-900 mt-1">
                r = {state.paper_reference.key_findings.break_even_threshold}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-slate-500">Bonferroni Significance α&apos;</div>
              <div className="text-2xl font-mono font-semibold text-slate-900 mt-1">
                {state.paper_reference.key_findings.bonferroni_significance_level}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white border border-slate-200 rounded-md p-5">
              <h4 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-3">
                <BookOpen className="w-4 h-4 text-blue-600" /> Paper Baseline Model Comparison
              </h4>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 font-medium">Model</th>
                    <th className="py-2 font-medium text-right">Paper-Reported AUC-ROC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {state.paper_reference.baseline_models.map((m) => (
                    <tr key={m.model}>
                      <td className="py-2.5 font-medium text-slate-900">{m.model}</td>
                      <td className="py-2.5 text-right font-mono">
                        {m.auc_roc.toFixed(3)} ± {m.std.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="bg-white border border-slate-200 rounded-md p-5">
              <h4 className="text-sm font-semibold text-slate-900 mb-3">Paper Sentiment Sensitivity Findings</h4>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Correlation</th>
                    <th className="py-2 font-medium">Paper-Reported Finding</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {state.paper_reference.sentiment_sensitivity.map((s) => (
                    <tr key={s.r}>
                      <td className="py-2 pr-3 font-mono font-semibold">r = {s.r.toFixed(2)}</td>
                      <td className="py-2 text-slate-700">{s.finding}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
