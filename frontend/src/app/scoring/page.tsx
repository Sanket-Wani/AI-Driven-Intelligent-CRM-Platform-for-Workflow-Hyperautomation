"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Play, RefreshCw, Sliders, Target } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, PRIORITY_COLORS } from "@/lib/api";
import { TooltipInfo } from "@/components/TooltipInfo";

interface ModelEvalEntry {
  model: string;
  auc_roc_mean: number;
  auc_roc_std: number;
  precision_mean: number;
  precision_std: number;
  recall_mean: number;
  recall_std: number;
  f1_mean: number;
  f1_std: number;
  fold_aucs: number[];
  elapsed_seconds: number;
}

interface ModelComparisonResponse {
  dataset: string;
  records: number;
  original_features: number;
  encoded_features: number;
  cv_folds: number;
  xgboost_config: { n_estimators: number; max_depth: number; learning_rate: number };
  models: ModelEvalEntry[];
  feature_importances: Array<{ feature: string; importance: number }>;
  generated_at: string;
}

interface ScoredLeadItem {
  lead_id: string;
  full_name: string;
  company: string;
  industry: string;
  lead_source: string;
  pipeline_stage: string;
  lead_status: string;
  conversion_status: string;
  conversion_probability: number;
  conversion_percentage: number;
  lead_priority: string;
  predicted_conversion: boolean;
}

interface ScoredLeadsResponse {
  items: ScoredLeadItem[];
  total: number;
  priority_counts: { High: number; Medium: number; Low: number };
}

export default function PredictiveScoringPage() {
  const [modelData, setModelData] = useState<ModelComparisonResponse | null>(null);
  const [scoredLeads, setScoredLeads] = useState<ScoredLeadsResponse | null>(null);
  const [training, setTraining] = useState(false);
  const [rescoring, setRescoring] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // What-If Simulator State
  const [whatIf, setWhatIf] = useState({
    website_visits: 6,
    page_views: 14,
    time_on_website: 880,
    email_engagement: 0.72,
    previous_interactions: 3,
    occupation: "Working Professional",
    tags: "Will revert after reading the email",
    lead_quality: "High in Relevance",
    last_activity: "SMS Sent",
  });
  const [simResult, setSimResult] = useState<{
    conversion_percentage: number;
    lead_priority: string;
    predicted_conversion: boolean;
  } | null>(null);
  const [simRunning, setSimRunning] = useState(false);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [mRes, lRes] = await Promise.all([
        apiFetch<ModelComparisonResponse>("/api/scoring/models"),
        apiFetch<ScoredLeadsResponse>("/api/scoring/leads"),
      ]);
      setModelData(mRes);
      setScoredLeads(lRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load ML scoring data");
    }
  }, []);

  useEffect(() => {
    loadAll();
    const onDemoUpdated = () => loadAll();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadAll]);

  const handleTrainModels = async () => {
    setTraining(true);
    setError(null);
    try {
      const res = await apiFetch<ModelComparisonResponse>("/api/scoring/train", { method: "POST" });
      setModelData(res);
      const lRes = await apiFetch<ScoredLeadsResponse>("/api/scoring/leads");
      setScoredLeads(lRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Training failed");
    } finally {
      setTraining(false);
    }
  };

  const handleRescoreAll = async () => {
    setRescoring(true);
    try {
      await apiFetch("/api/scoring/rescore-all", { method: "POST" });
      const lRes = await apiFetch<ScoredLeadsResponse>("/api/scoring/leads");
      setScoredLeads(lRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-scoring failed");
    } finally {
      setRescoring(false);
    }
  };

  const handleSimulate = async (e: React.FormEvent) => {
    e.preventDefault();
    setSimRunning(true);
    try {
      const res = await apiFetch<{
        conversion_percentage: number;
        lead_priority: string;
        predicted_conversion: boolean;
      }>("/api/scoring/simulate", {
        method: "POST",
        body: JSON.stringify(whatIf),
      });
      setSimResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setSimRunning(false);
    }
  };

  const chartData = (modelData?.models || []).map((m) => ({
    model: m.model,
    AUC: Number(m.auc_roc_mean.toFixed(4)),
    Precision: Number(m.precision_mean.toFixed(4)),
    Recall: Number(m.recall_mean.toFixed(4)),
    F1: Number(m.f1_mean.toFixed(4)),
  }));

  return (
    <div className="space-y-6">
      {/* Header Control Bar */}
      <div className="bg-white border border-slate-200 rounded-md p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Target className="w-4 h-4 text-blue-600" /> Predictive Lead Scoring &amp; Stratified 5-Fold CV
            <TooltipInfo term="Stratified K-Fold" />
          </h2>
          <p className="text-xs text-slate-500">
            Local ML training on {modelData?.records ?? 9240} synthetic records ({modelData?.encoded_features ?? 166} encoded
            features) · XGBoost (`n_estimators=200, max_depth=6, lr=0.1`).
          </p>
        </div>

        <button
          type="button"
          onClick={handleTrainModels}
          disabled={training}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          {training ? "Training 3 Models (5-Fold CV)..." : "Train & Evaluate All Models"}
        </button>
      </div>

      {error && <div className="p-3 rounded bg-rose-50 border border-rose-200 text-xs text-rose-700">{error}</div>}

      {/* Model Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 flex items-center">
              Live Synthetic Demo Model Comparison (Stratified 5-Fold CV)
              <TooltipInfo term="AUC-ROC" />
            </h3>
            <p className="text-xs text-slate-500">
              All metrics computed locally (mean ± standard deviation across 5 folds). Last run:{" "}
              {modelData?.generated_at ? modelData.generated_at.slice(0, 19).replace("T", " ") : "Pending"}
            </p>
          </div>
          <span className="px-2 py-0.5 rounded bg-blue-50 border border-blue-200 text-blue-700 text-[11px] font-medium">
            Computed Live Results
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Model</th>
                <th className="py-2 pr-4 font-medium">AUC-ROC (Mean ± Std)</th>
                <th className="py-2 pr-4 font-medium">Precision (Mean ± Std)</th>
                <th className="py-2 pr-4 font-medium">Recall (Mean ± Std)</th>
                <th className="py-2 pr-4 font-medium">F1-Score (Mean ± Std)</th>
                <th className="py-2 font-medium text-right">CV Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(modelData?.models || []).map((m) => (
                <tr key={m.model} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-semibold text-slate-900">{m.model}</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold text-blue-700">
                    {m.auc_roc_mean.toFixed(4)} ± {m.auc_roc_std.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono">
                    {m.precision_mean.toFixed(4)} ± {m.precision_std.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono">
                    {m.recall_mean.toFixed(4)} ± {m.recall_std.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono">
                    {m.f1_mean.toFixed(4)} ± {m.f1_std.toFixed(4)}
                  </td>
                  <td className="py-2.5 text-right font-mono text-slate-500">{m.elapsed_seconds}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Charts: Model Metrics Comparison & XGBoost Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">Model Metric Comparison</h3>
          <p className="text-xs text-slate-500 mb-4">5-Fold CV means across AUC-ROC, Precision, Recall, and F1</p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="model" tick={{ fontSize: 11, fill: "#334155" }} />
                <YAxis domain={[0.7, 1.0]} tick={{ fontSize: 11, fill: "#64748B" }} />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="AUC" fill="#2563EB" radius={[2, 2, 0, 0]} />
                <Bar dataKey="Precision" fill="#0F766E" radius={[2, 2, 0, 0]} />
                <Bar dataKey="Recall" fill="#64748B" radius={[2, 2, 0, 0]} />
                <Bar dataKey="F1" fill="#0284C7" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">XGBoost Top Feature Importances</h3>
          <p className="text-xs text-slate-500 mb-4">Gain-based feature importance extracted from trained XGBoost</p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={(modelData?.feature_importances || []).slice(0, 12)}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#64748B" }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={185}
                  tick={{ fontSize: 10, fill: "#334155" }}
                />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                <Bar dataKey="importance" name="Importance" fill="#2563EB" radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* What-If Simulator */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-3">
          <Sliders className="w-4 h-4 text-blue-600" /> Interactive XGBoost Lead Score Simulator
        </h3>
        <form onSubmit={handleSimulate} className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs items-end">
          <div>
            <label className="block font-medium text-slate-700 mb-1">Website Visits</label>
            <input
              type="number"
              min={0}
              value={whatIf.website_visits}
              onChange={(e) => setWhatIf({ ...whatIf, website_visits: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">Time on Website (sec)</label>
            <input
              type="number"
              min={0}
              value={whatIf.time_on_website}
              onChange={(e) => setWhatIf({ ...whatIf, time_on_website: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">Email Engagement (0-1)</label>
            <input
              type="number"
              step="0.05"
              min={0}
              max={1}
              value={whatIf.email_engagement}
              onChange={(e) => setWhatIf({ ...whatIf, email_engagement: Number(e.target.value) })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">Occupation</label>
            <select
              value={whatIf.occupation}
              onChange={(e) => setWhatIf({ ...whatIf, occupation: e.target.value })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded bg-white"
            >
              <option value="Working Professional">Working Professional</option>
              <option value="Businessman">Businessman</option>
              <option value="Unemployed">Unemployed</option>
              <option value="Student">Student</option>
            </select>
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">CRM Tag</label>
            <select
              value={whatIf.tags}
              onChange={(e) => setWhatIf({ ...whatIf, tags: e.target.value })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded bg-white"
            >
              <option value="Will revert after reading the email">Will revert after reading the email</option>
              <option value="Closed by Horizzon">Closed by Horizzon</option>
              <option value="Interested in other courses">Interested in other courses</option>
              <option value="Ringing">Ringing</option>
              <option value="Lost to EINS">Lost to EINS</option>
            </select>
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1">Lead Quality</label>
            <select
              value={whatIf.lead_quality}
              onChange={(e) => setWhatIf({ ...whatIf, lead_quality: e.target.value })}
              className="w-full px-2.5 py-1.5 border border-slate-200 rounded bg-white"
            >
              <option value="High in Relevance">High in Relevance</option>
              <option value="Might be">Might be</option>
              <option value="Not Sure">Not Sure</option>
              <option value="Low in Relevance">Low in Relevance</option>
              <option value="Worst">Worst</option>
            </select>
          </div>
          <div>
            <button
              type="submit"
              disabled={simRunning}
              className="w-full px-3 py-2 rounded bg-slate-900 text-white font-medium hover:bg-slate-800 disabled:opacity-50"
            >
              {simRunning ? "Predicting..." : "Score with XGBoost"}
            </button>
          </div>
          {simResult && (
            <div className="px-3 py-1.5 rounded border border-blue-200 bg-blue-50 flex items-center justify-between">
              <span className="font-mono font-semibold text-blue-800 text-sm">{simResult.conversion_percentage}%</span>
              <span className={`px-2 py-0.5 rounded border text-[11px] font-medium ${PRIORITY_COLORS[simResult.lead_priority]}`}>
                {simResult.lead_priority} · {simResult.predicted_conversion ? "Convert" : "No"}
              </span>
            </div>
          )}
        </form>
      </div>

      {/* CRM Scored Leads Interface */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">CRM Lead Scoring Queue</h3>
            <p className="text-xs text-slate-500">
              High: {scoredLeads?.priority_counts.High ?? 0} · Medium: {scoredLeads?.priority_counts.Medium ?? 0} · Low:{" "}
              {scoredLeads?.priority_counts.Low ?? 0}
            </p>
          </div>
          <button
            type="button"
            onClick={handleRescoreAll}
            disabled={rescoring}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-200 text-xs font-medium hover:bg-slate-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${rescoring ? "animate-spin" : ""}`} />
            {rescoring ? "Scoring..." : "Re-score All Leads"}
          </button>
        </div>

        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
              <tr>
                <th className="py-2 px-3 font-medium">Lead ID</th>
                <th className="py-2 px-3 font-medium">Name &amp; Company</th>
                <th className="py-2 px-3 font-medium">Stage</th>
                <th className="py-2 px-3 font-medium">Conversion Probability</th>
                <th className="py-2 px-3 font-medium">Priority</th>
                <th className="py-2 px-3 font-medium">Predicted Status</th>
                <th className="py-2 px-3 font-medium">CRM Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(scoredLeads?.items || []).slice(0, 40).map((l) => (
                <tr key={l.lead_id} className="hover:bg-slate-50">
                  <td className="py-2 px-3 font-mono">
                    <Link href={`/leads/${l.lead_id}`} className="text-blue-600 hover:underline">
                      {l.lead_id}
                    </Link>
                  </td>
                  <td className="py-2 px-3">
                    <Link href={`/leads/${l.lead_id}`} className="font-medium text-slate-900 hover:text-blue-600">
                      {l.full_name}
                    </Link>{" "}
                    <span className="text-slate-500">({l.company})</span>
                  </td>
                  <td className="py-2 px-3 text-slate-600">{l.pipeline_stage}</td>
                  <td className="py-2 px-3 font-mono font-semibold text-slate-900">{l.conversion_percentage}%</td>
                  <td className="py-2 px-3">
                    <span className={`px-2 py-0.5 rounded border text-[11px] font-medium ${PRIORITY_COLORS[l.lead_priority]}`}>
                      {l.lead_priority}
                    </span>
                  </td>
                  <td className="py-2 px-3">{l.predicted_conversion ? "Likely Convert" : "Unlikely"}</td>
                  <td className="py-2 px-3 text-slate-500">{l.conversion_status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
