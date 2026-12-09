"use client";

import React, { useCallback, useEffect, useState } from "react";
import { BarChart3, Download, FileSpreadsheet, FileText, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch } from "@/lib/api";

interface SimulationResponse {
  disclaimer: string;
  ds3_summary: {
    total_records: number;
    features_count: number;
    won_rate_pct: number;
    avg_deal_value_usd: number;
  };
  paradigms: Array<{
    paradigm: string;
    mean_cycle_days: number;
    description: string;
    ds3_sample_count: number;
    ds3_win_rate_pct: number;
  }>;
  speedup_scenarios: Array<{
    scenario: string;
    speedup: string;
    multiplier: number;
    projected_mean_days: number;
  }>;
}

interface ReportData {
  report_type: string;
  title: string;
  generated_at: string;
  data_origin_notice: string;
  summary: Record<string, unknown>;
  columns: string[];
  rows: Array<Record<string, unknown>>;
}

const REPORT_LIST = [
  { id: "lead_conversion", label: "1. Lead Conversion Report" },
  { id: "model_performance", label: "2. Model Performance Report" },
  { id: "sentiment_analysis", label: "3. Sentiment Analysis Report" },
  { id: "agent_execution", label: "4. Agent Execution Report" },
  { id: "correlation_sensitivity", label: "5. Correlation Sensitivity Report" },
  { id: "feature_importance", label: "6. Feature Importance Report" },
  { id: "sales_pipeline_simulation", label: "7. Sales Pipeline Simulation Report" },
];

export default function AnalyticsPage() {
  const [sim, setSim] = useState<SimulationResponse | null>(null);
  const [selectedScenario, setSelectedScenario] = useState("Aggressive");
  const [selectedReportId, setSelectedReportId] = useState("lead_conversion");
  const [report, setReport] = useState<ReportData | null>(null);
  const [loadingReport, setLoadingReport] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSimulation = useCallback(async () => {
    try {
      const res = await apiFetch<SimulationResponse>("/api/reports/simulation");
      setSim(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load simulation");
    }
  }, []);

  const loadReport = useCallback(async (repId: string) => {
    setLoadingReport(true);
    setError(null);
    try {
      const res = await apiFetch<ReportData>(`/api/reports/${repId}`);
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate report");
    } finally {
      setLoadingReport(false);
    }
  }, []);

  useEffect(() => {
    loadSimulation();
    loadReport(selectedReportId);
    const onDemoUpdated = () => {
      loadSimulation();
      loadReport(selectedReportId);
    };
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadSimulation, loadReport, selectedReportId]);

  const activeScenario = sim?.speedup_scenarios.find((s) => s.scenario === selectedScenario);

  return (
    <div className="space-y-6">
      {/* Appendix Sales Pipeline Simulation */}
      <div className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-blue-600" /> Appendix: Sales Pipeline Deployment Simulation (DS-3)
            </h2>
            <p className="text-xs text-slate-500">
              Dataset DS-3: {sim?.ds3_summary.total_records.toLocaleString() ?? "8,800"} synthetic B2B pipeline deals (
              {sim?.ds3_summary.won_rate_pct ?? 47}% Won).
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-50 border border-amber-200 text-amber-900 text-[11px] font-medium">
            <Info className="w-3.5 h-3.5" /> Parametric Simulation Projections (Not Measured Production Telemetry)
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Paradigm Comparison */}
          <div className="border border-slate-200 rounded-md p-4 space-y-3">
            <h3 className="text-xs font-semibold text-slate-900">Automation Paradigm Mean Sales Cycle (Days)</h3>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sim?.paradigms || []} margin={{ top: 8, right: 16, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="paradigm" tick={{ fontSize: 11, fill: "#334155" }} />
                  <YAxis unit="d" tick={{ fontSize: 11, fill: "#64748B" }} />
                  <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                  <Bar dataKey="mean_cycle_days" name="Mean Cycle (Days)" radius={[3, 3, 0, 0]}>
                    {(sim?.paradigms || []).map((p, i) => (
                      <Cell key={p.paradigm} fill={i === 2 ? "#2563EB" : i === 1 ? "#0284C7" : "#94A3B8"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-1.5 font-medium">Paradigm</th>
                  <th className="py-1.5 font-medium text-right">Mean Cycle</th>
                  <th className="py-1.5 font-medium text-right">DS-3 Deals</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(sim?.paradigms || []).map((p) => (
                  <tr key={p.paradigm}>
                    <td className="py-1.5 font-medium text-slate-800">{p.paradigm}</td>
                    <td className="py-1.5 text-right font-mono font-semibold">{p.mean_cycle_days} days</td>
                    <td className="py-1.5 text-right font-mono text-slate-500">{p.ds3_sample_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Speedup Scenarios */}
          <div className="border border-slate-200 rounded-md p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-slate-900">Parametric Speedup Scenarios (Baseline 26.1d)</h3>
              <select
                value={selectedScenario}
                onChange={(e) => setSelectedScenario(e.target.value)}
                className="px-2 py-1 text-xs border border-slate-200 rounded bg-white"
              >
                {(sim?.speedup_scenarios || []).map((s) => (
                  <option key={s.scenario} value={s.scenario}>
                    {s.scenario} ({s.speedup})
                  </option>
                ))}
              </select>
            </div>

            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sim?.speedup_scenarios || []} margin={{ top: 8, right: 16, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="scenario" tick={{ fontSize: 11, fill: "#334155" }} />
                  <YAxis unit="d" tick={{ fontSize: 11, fill: "#64748B" }} />
                  <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                  <Bar dataKey="projected_mean_days" name="Projected Mean (Days)" radius={[3, 3, 0, 0]}>
                    {(sim?.speedup_scenarios || []).map((s) => (
                      <Cell key={s.scenario} fill={s.scenario === selectedScenario ? "#2563EB" : "#64748B"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {activeScenario && (
              <div className="p-2.5 rounded bg-blue-50 border border-blue-200 text-xs text-blue-900 flex items-center justify-between">
                <span>
                  Selected Scenario: <strong>{activeScenario.scenario}</strong> ({activeScenario.speedup} speedup)
                </span>
                <span className="font-mono font-semibold">
                  Projected Mean: {activeScenario.projected_mean_days} days (-
                  {(26.1 - activeScenario.projected_mean_days).toFixed(1)}d vs Manual)
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Reports & Exports */}
      <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Analytical Reports &amp; Exports</h2>
            <p className="text-xs text-slate-500">
              Select any report to inspect computed demo results and export as CSV, JSON, or PDF.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={`/api/reports/${selectedReportId}/export?format=csv`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-200 bg-white text-xs font-medium hover:bg-slate-50"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600" /> Export CSV
            </a>
            <a
              href={`/api/reports/${selectedReportId}/export?format=json`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-200 bg-white text-xs font-medium hover:bg-slate-50"
            >
              <Download className="w-3.5 h-3.5 text-blue-600" /> Export JSON
            </a>
            <a
              href={`/api/reports/${selectedReportId}/export?format=pdf`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-700"
            >
              <FileText className="w-3.5 h-3.5" /> Export PDF
            </a>
          </div>
        </div>

        {/* 7 Report Pills */}
        <div className="flex flex-wrap gap-1.5 border-b border-slate-200 pb-3">
          {REPORT_LIST.map((r) => (
            <button
              key={r.id}
              type="button"
              onClick={() => setSelectedReportId(r.id)}
              className={`px-2.5 py-1.5 rounded text-xs font-medium border ${
                selectedReportId === r.id
                  ? "bg-blue-600 text-white border-blue-600"
                  : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
              }`}
            >
              {r.label}
            </button>
          ))}
        </div>

        {error && <div className="p-3 rounded bg-rose-50 border border-rose-200 text-xs text-rose-700">{error}</div>}

        {loadingReport ? (
          <div className="py-8 text-center text-xs text-slate-400">Generating report from live backend state...</div>
        ) : report ? (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-50 border border-slate-200 rounded p-3 text-xs">
              <div>
                <div className="font-semibold text-slate-900">{report.title}</div>
                <div className="text-[11px] text-slate-500">{report.data_origin_notice}</div>
              </div>
              <div className="font-mono text-[11px] text-slate-500">Generated: {report.generated_at}</div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    {report.columns.map((col) => (
                      <th key={col} className="py-2 px-3 font-medium whitespace-nowrap">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      {report.columns.map((col) => (
                        <td key={col} className="py-2 px-3 font-mono text-slate-700 whitespace-nowrap">
                          {String(row[col] ?? "")}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
