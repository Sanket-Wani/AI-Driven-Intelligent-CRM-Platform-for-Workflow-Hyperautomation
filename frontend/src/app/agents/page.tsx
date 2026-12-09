"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Bot,
  CheckCircle2,
  Clock,
  Loader2,
  Play,
  Terminal,
  XCircle,
} from "lucide-react";
import { apiFetch } from "@/lib/api";

interface WorkflowNode {
  id: string;
  name: string;
  stage: string;
  status: "Pending" | "Running" | "Completed" | "Failed";
  duration_ms?: number;
  summary?: string;
  output?: Record<string, unknown>;
}

interface WorkflowLog {
  timestamp: string;
  node: string;
  level: string;
  message: string;
}

interface WorkflowRun {
  run_id: string;
  target_lead_id: string;
  scenario_name?: string;
  status: string;
  started_at: string;
  completed_at?: string;
  nodes: WorkflowNode[];
  logs: WorkflowLog[];
}

interface TopologyResponse {
  stages: string[];
  edges: Array<{ from: string; to: string; label: string }>;
  available_leads: Array<{
    lead_id: string;
    full_name: string;
    company: string;
    pipeline_stage: string;
    verification_status: string;
    conversion_probability: number;
  }>;
  recent_runs: WorkflowRun[];
  simulated_notice: string;
}

const DEFAULT_NODES: WorkflowNode[] = [
  { id: "discovery", name: "Lead Discovery Agent", stage: "Lead Discovery", status: "Pending" },
  { id: "verification", name: "Verification Agent", stage: "Verification", status: "Pending" },
  { id: "email", name: "Email Agent", stage: "Contact", status: "Pending" },
  { id: "voice", name: "Voice Agent", stage: "Contact", status: "Pending" },
  { id: "followup", name: "Follow-up Agent", stage: "Nurturing", status: "Pending" },
  { id: "onboarding", name: "Onboarding Agent", stage: "Onboarding", status: "Pending" },
];

const STATUS_STYLE: Record<string, string> = {
  Pending: "border-slate-200 bg-white text-slate-600",
  Running: "border-blue-500 bg-blue-50 text-blue-800 ring-2 ring-blue-100",
  Completed: "border-emerald-300 bg-emerald-50/70 text-emerald-900",
  Failed: "border-rose-300 bg-rose-50 text-rose-900",
};

function StatusIcon({ status }: { status: string }) {
  if (status === "Completed") return <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />;
  if (status === "Failed") return <XCircle className="w-4 h-4 text-rose-600 shrink-0" />;
  if (status === "Running") return <Loader2 className="w-4 h-4 text-blue-600 animate-spin shrink-0" />;
  return <Clock className="w-4 h-4 text-slate-400 shrink-0" />;
}

export default function AgentsPage() {
  const [topology, setTopology] = useState<TopologyResponse | null>(null);
  const [selectedLeadId, setSelectedLeadId] = useState<string>("");
  const [discoverNew, setDiscoverNew] = useState(false);
  const [simulateFailure, setSimulateFailure] = useState(false);

  const [activeRun, setActiveRun] = useState<WorkflowRun | null>(null);
  const [displayNodes, setDisplayNodes] = useState<WorkflowNode[]>(DEFAULT_NODES);
  const [selectedNodeId, setSelectedNodeId] = useState<string>("discovery");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadTopology = useCallback(async () => {
    try {
      const res = await apiFetch<TopologyResponse>("/api/agents/topology");
      setTopology(res);
      if (!selectedLeadId && res.available_leads.length > 0) {
        setSelectedLeadId(res.available_leads[0].lead_id);
      }
      if (res.recent_runs.length > 0 && !activeRun) {
        setActiveRun(res.recent_runs[0]);
        setDisplayNodes(res.recent_runs[0].nodes);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load agent topology");
    }
  }, [selectedLeadId, activeRun]);

  useEffect(() => {
    loadTopology();
    const onDemoUpdated = () => loadTopology();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadTopology]);

  const handleRunWorkflow = async () => {
    setRunning(true);
    setError(null);
    // Reset visual states to Pending, then show Running on Discovery while real backend executes
    setDisplayNodes(
      DEFAULT_NODES.map((n, i) => ({
        ...n,
        status: i === 0 ? "Running" : "Pending",
      }))
    );

    try {
      const res = await apiFetch<WorkflowRun>("/api/agents/run", {
        method: "POST",
        body: JSON.stringify({
          lead_id: discoverNew ? null : selectedLeadId || null,
          discover_new_lead: discoverNew,
          simulate_failure: simulateFailure,
        }),
      });

      // Step through actual backend node results sequentially so user sees real transitions
      const finalNodes = res.nodes;
      for (let idx = 0; idx < finalNodes.length; idx++) {
        setDisplayNodes(
          finalNodes.map((n, j) => {
            if (j < idx) return n;
            if (j === idx) return { ...n, status: n.status === "Pending" ? "Pending" : "Running" };
            return { ...n, status: "Pending" };
          })
        );
        await new Promise((r) => setTimeout(r, 140));
        setDisplayNodes(finalNodes.map((n, j) => (j <= idx ? n : { ...n, status: "Pending" })));
      }

      setDisplayNodes(finalNodes);
      setActiveRun(res);
      setSelectedNodeId(res.status === "Failed" ? "verification" : "followup");
      await loadTopology();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Workflow execution failed");
      setDisplayNodes(DEFAULT_NODES);
    } finally {
      setRunning(false);
    }
  };

  const nodeMap = Object.fromEntries(displayNodes.map((n) => [n.id, n]));
  const inspectedNode = nodeMap[selectedNodeId] || displayNodes[0];

  const renderNodeCard = (nodeId: string) => {
    const node = nodeMap[nodeId];
    if (!node) return null;
    const isSelected = selectedNodeId === nodeId;
    return (
      <button
        type="button"
        onClick={() => setSelectedNodeId(nodeId)}
        className={`w-full text-left p-3.5 rounded-md border transition-all ${
          STATUS_STYLE[node.status] || STATUS_STYLE.Pending
        } ${isSelected ? "ring-2 ring-blue-600 border-blue-600" : "hover:border-slate-400"}`}
      >
        <div className="flex items-center justify-between gap-2 mb-1">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">{node.stage}</span>
          <StatusIcon status={node.status} />
        </div>
        <div className="text-xs font-semibold text-slate-900">{node.name}</div>
        <div className="mt-1.5 flex items-center justify-between text-[11px]">
          <span className="font-medium">{node.status}</span>
          {node.duration_ms ? <span className="font-mono text-slate-400">{node.duration_ms}ms</span> : null}
        </div>
      </button>
    );
  };

  return (
    <div className="space-y-6">
      {/* Simulated Banner & Execution Controls */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <Bot className="w-4 h-4 text-blue-600" /> Six-Stage Simulated Multi-Agent DAG Orchestration
            </h2>
            <p className="text-xs text-slate-500">
              {topology?.simulated_notice || "Simulated orchestration engine — no external email, voice, or LLM services."}
            </p>
          </div>
          <span className="px-2.5 py-1 rounded bg-amber-50 border border-amber-200 text-amber-800 text-[11px] font-medium">
            Simulated Local DAG Engine
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 pt-2 border-t border-slate-100 text-xs">
          <label className="inline-flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={discoverNew}
              onChange={(e) => setDiscoverNew(e.target.checked)}
              className="rounded border-slate-300 text-blue-600"
            />
            <span>Discover &amp; Create New Lead</span>
          </label>

          {!discoverNew && (
            <div className="flex items-center gap-2">
              <span className="text-slate-500">Target Lead:</span>
              <select
                value={selectedLeadId}
                onChange={(e) => setSelectedLeadId(e.target.value)}
                className="px-2.5 py-1.5 border border-slate-200 rounded-md bg-white text-xs min-w-[260px]"
              >
                {(topology?.available_leads || []).map((l) => (
                  <option key={l.lead_id} value={l.lead_id}>
                    {l.lead_id} — {l.full_name} ({l.company}) [{l.pipeline_stage}]
                  </option>
                ))}
              </select>
            </div>
          )}

          <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-600">
            <input
              type="checkbox"
              checked={simulateFailure}
              onChange={(e) => setSimulateFailure(e.target.checked)}
              className="rounded border-slate-300 text-rose-600"
            />
            <span>Simulate Verification Failure</span>
          </label>

          <button
            type="button"
            onClick={handleRunWorkflow}
            disabled={running}
            className="ml-auto inline-flex items-center gap-1.5 px-4 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? "Executing DAG..." : "Run Workflow"}
          </button>
        </div>

        {error && <div className="p-2.5 rounded bg-rose-50 border border-rose-200 text-xs text-rose-700">{error}</div>}
      </div>

      {/* Visual DAG Canvas */}
      <div className="bg-white border border-slate-200 rounded-md p-6">
        <div className="flex items-center justify-between mb-4">
          <div className="text-xs font-semibold text-slate-700">
            Interactive Workflow DAG{" "}
            {activeRun ? (
              <span className="ml-2 font-mono font-normal text-slate-500">
                Run {activeRun.run_id} · Target:{" "}
                <Link href={`/leads/${activeRun.target_lead_id}`} className="text-blue-600 hover:underline">
                  {activeRun.target_lead_id}
                </Link>
              </span>
            ) : null}
          </div>
          <span className="text-[11px] text-slate-400">Click any agent node to inspect outputs &amp; logs</span>
        </div>

        <div className="overflow-x-auto pb-2">
          <div className="min-w-[820px] grid grid-cols-11 items-center gap-2">
            {/* Node 1: Discovery */}
            <div className="col-span-2">{renderNodeCard("discovery")}</div>

            {/* Arrow */}
            <div className="col-span-1 flex justify-center text-slate-400 text-xs font-mono">───▶</div>

            {/* Node 2: Verification */}
            <div className="col-span-2">{renderNodeCard("verification")}</div>

            {/* Branching Arrow */}
            <div className="col-span-1 flex flex-col items-center justify-center text-slate-400 text-xs font-mono space-y-6">
              <span>──▶</span>
              <span>──▶</span>
            </div>

            {/* Parallel Contact Nodes: Email & Voice */}
            <div className="col-span-2 space-y-3">
              {renderNodeCard("email")}
              {renderNodeCard("voice")}
            </div>

            {/* Merge Arrow */}
            <div className="col-span-1 flex flex-col items-center justify-center text-slate-400 text-xs font-mono space-y-6">
              <span>──▶</span>
              <span>──▶</span>
            </div>

            {/* Follow-up -> Onboarding */}
            <div className="col-span-2 space-y-3">
              {renderNodeCard("followup")}
              <div className="text-center text-slate-400 text-[11px] font-mono">▼ triggers conversion gate</div>
              {renderNodeCard("onboarding")}
            </div>
          </div>
        </div>
      </div>

      {/* Node Inspector + Live Execution Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Node Inspector: {inspectedNode?.name}</h3>
            <span className="text-xs font-medium px-2 py-0.5 rounded bg-slate-100 border border-slate-200">
              {inspectedNode?.status}
            </span>
          </div>
          <p className="text-xs text-slate-600">{inspectedNode?.summary || "Run workflow to view live agent output."}</p>
          <div className="bg-slate-900 text-slate-100 rounded-md p-3 text-[11px] font-mono overflow-x-auto max-h-64 overflow-y-auto">
            <pre>{JSON.stringify(inspectedNode?.output || { status: inspectedNode?.status }, null, 2)}</pre>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Terminal className="w-4 h-4 text-blue-600" /> Execution Logs &amp; Timestamps
          </h3>
          <div className="bg-slate-900 text-slate-100 rounded-md p-3 text-[11px] font-mono space-y-1.5 max-h-64 overflow-y-auto">
            {(activeRun?.logs || []).length === 0 ? (
              <div className="text-slate-400">No execution logs yet. Click &ldquo;Run Workflow&rdquo; above.</div>
            ) : (
              activeRun?.logs.map((entry, idx) => (
                <div key={idx} className="leading-relaxed">
                  <span className="text-slate-400">[{entry.timestamp.slice(11, 19)}]</span>{" "}
                  <span className={entry.level === "ERROR" ? "text-rose-400 font-bold" : "text-emerald-400"}>
                    [{entry.node}]
                  </span>{" "}
                  <span>{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Recent Workflow Runs History */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Recent Workflow Executions</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Run ID</th>
                <th className="py-2 pr-4 font-medium">Target Lead</th>
                <th className="py-2 pr-4 font-medium">Scenario</th>
                <th className="py-2 pr-4 font-medium">Status</th>
                <th className="py-2 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(topology?.recent_runs || []).slice(0, 10).map((run) => (
                <tr key={run.run_id} className="hover:bg-slate-50">
                  <td className="py-2 pr-4 font-mono text-slate-700">{run.run_id}</td>
                  <td className="py-2 pr-4">
                    <Link href={`/leads/${run.target_lead_id}`} className="text-blue-600 hover:underline font-mono">
                      {run.target_lead_id}
                    </Link>
                  </td>
                  <td className="py-2 pr-4 text-slate-700">{run.scenario_name}</td>
                  <td className="py-2 pr-4">
                    <span
                      className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                        run.status === "Completed"
                          ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                          : "bg-rose-50 text-rose-700 border-rose-200"
                      }`}
                    >
                      {run.status}
                    </span>
                  </td>
                  <td className="py-2 text-right">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveRun(run);
                        setDisplayNodes(run.nodes);
                      }}
                      className="text-blue-600 hover:underline font-medium"
                    >
                      Load into Canvas
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
