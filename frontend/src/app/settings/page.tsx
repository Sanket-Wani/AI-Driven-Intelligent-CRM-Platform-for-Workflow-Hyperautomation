"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Database, RotateCcw, Settings as SettingsIcon, Shield, Sparkles } from "lucide-react";
import { apiFetch } from "@/lib/api";

interface DemoStatusResponse {
  demo_mode: boolean;
  random_seed: number;
  database_path: string;
  data_directory: string;
  counts: {
    leads: number;
    conversations: number;
    workflow_runs: number;
    experiment_runs: number;
  };
  experiment_defaults: {
    primary_model: string;
    n_estimators: number;
    max_depth: number;
    learning_rate: number;
    cv_folds: number;
    bonferroni_threshold: number;
    break_even_correlation: number;
    correlation_levels: number[];
  };
  integrations: Array<{
    service: string;
    mode: string;
    external_api: boolean;
  }>;
}

export default function SettingsPage() {
  const [status, setStatus] = useState<DemoStatusResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const res = await apiFetch<DemoStatusResponse>("/api/demo/status");
      setStatus(res);
    } catch {
      // handled gracefully
    }
  }, []);

  useEffect(() => {
    loadStatus();
    const onDemoUpdated = () => loadStatus();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadStatus]);

  const handleReset = async () => {
    setBusy("reset");
    setMsg(null);
    try {
      await apiFetch("/api/demo/reset", { method: "POST" });
      setMsg("Demo database restored to initial deterministic seed (Seed 42).");
      await loadStatus();
      window.dispatchEvent(new Event("crm-demo-updated"));
    } finally {
      setBusy(null);
    }
  };

  const handleLoadScenario = async () => {
    setBusy("scenario");
    setMsg(null);
    try {
      await apiFetch("/api/demo/load-sample-scenario", { method: "POST" });
      setMsg("Coherent sample scenario loaded: all ML benchmarks, 7 correlation runs, ablation & agent runs populated.");
      await loadStatus();
      window.dispatchEvent(new Event("crm-demo-updated"));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-md p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <SettingsIcon className="w-4 h-4 text-blue-600" /> Demo Environment &amp; Experimental Configuration
          </h2>
          <p className="text-xs text-slate-500">
            Reproducible local demonstration controls (Seed = {status?.random_seed ?? 42}, SQLite + local CSV storage).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleLoadScenario}
            disabled={busy !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {busy === "scenario" ? "Loading Showcase Scenario..." : "Load Sample Scenario"}
          </button>
          <button
            type="button"
            onClick={handleReset}
            disabled={busy !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            {busy === "reset" ? "Resetting..." : "Reset Demo Data"}
          </button>
        </div>
      </div>

      {msg && (
        <div className="px-4 py-2.5 rounded-md bg-emerald-50 border border-emerald-200 text-xs text-emerald-800">{msg}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Local Persistence Counts */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Database className="w-4 h-4 text-blue-600" /> Local Storage State
          </h3>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded border border-slate-200 bg-slate-50">
              <div className="text-slate-500">CRM Synthetic Leads</div>
              <div className="text-xl font-mono font-semibold mt-0.5">{status?.counts.leads ?? 0}</div>
            </div>
            <div className="p-3 rounded border border-slate-200 bg-slate-50">
              <div className="text-slate-500">Simulated Conversations</div>
              <div className="text-xl font-mono font-semibold mt-0.5">{status?.counts.conversations ?? 0}</div>
            </div>
            <div className="p-3 rounded border border-slate-200 bg-slate-50">
              <div className="text-slate-500">Agent Workflow Runs</div>
              <div className="text-xl font-mono font-semibold mt-0.5">{status?.counts.workflow_runs ?? 0}</div>
            </div>
            <div className="p-3 rounded border border-slate-200 bg-slate-50">
              <div className="text-slate-500">Saved Experiment Runs</div>
              <div className="text-xl font-mono font-semibold mt-0.5">{status?.counts.experiment_runs ?? 0}</div>
            </div>
          </div>
          <div className="text-[11px] text-slate-500 font-mono space-y-1 pt-1">
            <div className="truncate">SQLite DB: {status?.database_path}</div>
            <div className="truncate">CSV Data Dir: {status?.data_directory}</div>
          </div>
        </div>

        {/* Research Parameters */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Research Paper ML Parameters</h3>
          <dl className="grid grid-cols-2 gap-y-2 text-xs">
            <dt className="text-slate-500">Primary Model</dt>
            <dd className="font-mono text-slate-900">{status?.experiment_defaults.primary_model ?? "XGBoost"}</dd>
            <dt className="text-slate-500">n_estimators / max_depth / lr</dt>
            <dd className="font-mono text-slate-900">
              {status?.experiment_defaults.n_estimators ?? 200} / {status?.experiment_defaults.max_depth ?? 6} /{" "}
              {status?.experiment_defaults.learning_rate ?? 0.1}
            </dd>
            <dt className="text-slate-500">Cross-Validation</dt>
            <dd className="font-mono text-slate-900">Stratified {status?.experiment_defaults.cv_folds ?? 5}-Fold</dd>
            <dt className="text-slate-500">Bonferroni Threshold</dt>
            <dd className="font-mono text-slate-900">{status?.experiment_defaults.bonferroni_threshold ?? 0.0071}</dd>
            <dt className="text-slate-500">Break-Even Correlation</dt>
            <dd className="font-mono text-slate-900">r = {status?.experiment_defaults.break_even_correlation ?? 0.05}</dd>
            <dt className="text-slate-500">Correlation Grid</dt>
            <dd className="font-mono text-slate-900">
              {(status?.experiment_defaults.correlation_levels || []).map((v) => v.toFixed(2)).join(", ")}
            </dd>
          </dl>
        </div>
      </div>

      {/* Simulated Integration Boundaries */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-3">
          <Shield className="w-4 h-4 text-emerald-600" /> Local-Only Isolation &amp; Simulated Integrations
        </h3>
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 pr-4 font-medium">Component</th>
              <th className="py-2 pr-4 font-medium">Execution Mode</th>
              <th className="py-2 font-medium text-right">External API Dependency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {(status?.integrations || []).map((item) => (
              <tr key={item.service}>
                <td className="py-2.5 pr-4 font-medium text-slate-900">{item.service}</td>
                <td className="py-2.5 pr-4 text-slate-600">{item.mode}</td>
                <td className="py-2.5 text-right">
                  <span className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 text-[11px] font-medium">
                    None (100% Local)
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
