"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock,
  MessageSquare,
  Target,
  TrendingUp,
  Users,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch } from "@/lib/api";
import { TooltipInfo } from "@/components/TooltipInfo";

interface DashboardOverview {
  kpis: {
    total_leads: number;
    qualified_leads: number;
    converted_leads: number;
    conversion_rate: number;
    average_lead_score: number;
    active_ai_agents: number;
    total_conversations: number;
    automated_tasks_completed: number;
  };
  funnel: Array<{ stage: string; count: number; percentage: number }>;
  conversion_trends: Array<{
    period: string;
    new_leads: number;
    converted_leads: number;
    conversion_rate: number;
  }>;
  distributions: {
    by_source: Array<{ name: string; value: number }>;
    by_industry: Array<{ name: string; value: number }>;
    by_status: Array<{ name: string; value: number }>;
    by_probability: Array<{ name: string; value: number }>;
  };
  agent_activity: {
    completed_tasks: number;
    pending_tasks: number;
    failed_tasks: number;
    total_runs: number;
    recent_activities: Array<{
      id: number;
      lead_id: string;
      activity_type: string;
      description: string;
      actor: string;
      created_at: string;
    }>;
  };
}

const DIST_TABS = [
  { key: "by_source", label: "By Source" },
  { key: "by_industry", label: "By Industry" },
  { key: "by_status", label: "By Status" },
  { key: "by_probability", label: "By Probability" },
] as const;

export default function OverviewDashboardPage() {
  const [data, setData] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [distTab, setDistTab] = useState<(typeof DIST_TABS)[number]["key"]>("by_source");

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<DashboardOverview>("/api/dashboard/overview");
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverview();
    const onDemoUpdated = () => loadOverview();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadOverview]);

  if (loading && !data) {
    return (
      <div className="space-y-4">
        <div className="h-10 bg-white border border-slate-200 rounded-md animate-pulse" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="p-6 bg-white border border-rose-200 rounded-md text-sm text-rose-700">
        {error || "Unable to load overview data."}
        <button onClick={loadOverview} className="ml-3 underline font-medium">
          Retry
        </button>
      </div>
    );
  }

  const { kpis, funnel, conversion_trends, distributions, agent_activity } = data;
  const distData = distributions[distTab];

  const kpiCards = [
    { label: "Total Leads", value: kpis.total_leads, icon: Users, sub: "Synthetic B2B CRM records" },
    { label: "Qualified Leads", value: kpis.qualified_leads, icon: CheckCircle2, sub: "Qualified, Nurturing, Converted" },
    { label: "Converted Leads", value: kpis.converted_leads, icon: TrendingUp, sub: "Closed-won accounts" },
    { label: "Conversion Rate", value: `${kpis.conversion_rate}%`, icon: Activity, sub: "Converted / Total leads" },
    {
      label: "Average Lead Score",
      value: `${kpis.average_lead_score}%`,
      icon: Target,
      sub: "Trained XGBoost probability",
      tooltip: "AUC-ROC",
    },
    { label: "Active AI Agents", value: kpis.active_ai_agents, icon: Bot, sub: "6-stage simulated DAG" },
    { label: "Total Conversations", value: kpis.total_conversations, icon: MessageSquare, sub: "Simulated voice & email threads" },
    { label: "Automated Tasks Completed", value: kpis.automated_tasks_completed, icon: CheckCircle2, sub: "Executed workflow nodes" },
  ];

  return (
    <div className="space-y-6">
      {/* Synthetic Notice + Quick Links */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-white border border-slate-200 rounded-md px-4 py-3">
        <div className="text-xs text-slate-600">
          <span className="font-semibold text-slate-900">Synthetic CRM Overview:</span> All KPIs, pipeline counts, and
          scores below are dynamically calculated from the local SQLite demonstration database and trained XGBoost model.
        </div>
        <div className="flex items-center gap-2 text-xs">
          <Link
            href="/research"
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded bg-blue-600 text-white font-medium hover:bg-blue-700"
          >
            Open Research Lab <ArrowRight className="w-3.5 h-3.5" />
          </Link>
          <Link
            href="/agents"
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 bg-white text-slate-700 font-medium hover:bg-slate-50"
          >
            Run Agent Workflow
          </Link>
        </div>
      </div>

      {/* 8 KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {kpiCards.map((card) => {
          const Icon = card.icon;
          return (
            <div key={card.label} className="bg-white border border-slate-200 rounded-md p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500 flex items-center">
                  {card.label}
                  {card.tooltip && <TooltipInfo term={card.tooltip} />}
                </span>
                <Icon className="w-4 h-4 text-blue-600" />
              </div>
              <div className="mt-2 text-2xl font-semibold text-slate-900 tabular-nums">{card.value}</div>
              <div className="mt-1 text-[11px] text-slate-500">{card.sub}</div>
            </div>
          );
        })}
      </div>

      {/* A. Lead Pipeline Funnel */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">A. Six-Stage Lead Pipeline Funnel</h2>
            <p className="text-xs text-slate-500">
              Click any stage to filter leads. Updates immediately when stages change in Leads or AI Agents.
            </p>
          </div>
          <Link href="/leads" className="text-xs font-medium text-blue-600 hover:underline">
            Manage Leads →
          </Link>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 mb-4">
          {funnel.map((step, idx) => (
            <Link
              key={step.stage}
              href={`/leads?stage=${encodeURIComponent(step.stage)}`}
              className="group border border-slate-200 rounded-md p-3 hover:border-blue-400 hover:bg-blue-50/30 transition-colors"
            >
              <div className="text-[11px] text-slate-400 font-medium">Stage {idx + 1}</div>
              <div className="text-xs font-semibold text-slate-800 mt-0.5 truncate">{step.stage}</div>
              <div className="mt-2 flex items-baseline justify-between">
                <span className="text-xl font-semibold text-slate-900 tabular-nums">{step.count}</span>
                <span className="text-xs text-slate-500 tabular-nums">{step.percentage}%</span>
              </div>
              <div className="mt-2 h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                <div className="h-full bg-blue-600 rounded-full" style={{ width: `${Math.max(4, step.percentage)}%` }} />
              </div>
            </Link>
          ))}
        </div>
      </div>

      {/* B. Conversion Trends & C. Lead Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-900">B. Lead Conversion Trends</h2>
            <p className="text-xs text-slate-500">Monthly inbound leads vs converted leads in local demo dataset</p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={conversion_trends} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="period" tick={{ fontSize: 11, fill: "#64748B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#64748B" }} />
                <Tooltip
                  contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }}
                />
                <Line
                  type="monotone"
                  dataKey="new_leads"
                  name="Total Leads"
                  stroke="#94A3B8"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="converted_leads"
                  name="Converted Leads"
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">C. Lead Distribution</h2>
              <p className="text-xs text-slate-500">Segment breakdown across CRM records</p>
            </div>
            <div className="inline-flex rounded-md border border-slate-200 p-0.5 bg-slate-50">
              {DIST_TABS.map((t) => (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setDistTab(t.key)}
                  className={`px-2 py-1 text-[11px] font-medium rounded ${
                    distTab === t.key ? "bg-white text-blue-700 shadow-sm" : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distData} layout="vertical" margin={{ top: 4, right: 20, left: 20, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#64748B" }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={120}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                <Bar dataKey="value" name="Leads" radius={[0, 3, 3, 0]}>
                  {distData.map((_, idx) => (
                    <Cell key={idx} fill={idx === 0 ? "#2563EB" : "#64748B"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* D. AI Agent Activity */}
      <div className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">D. AI Agent Activity &amp; Execution Queue</h2>
            <p className="text-xs text-slate-500">Recent simulated orchestration tasks logged in SQLite</p>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 font-medium">
              <CheckCircle2 className="w-3.5 h-3.5" /> Completed: {agent_activity.completed_tasks}
            </span>
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-100 text-slate-700 border border-slate-200 font-medium">
              <Clock className="w-3.5 h-3.5" /> Pending: {agent_activity.pending_tasks}
            </span>
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-50 text-rose-700 border border-rose-200 font-medium">
              <XCircle className="w-3.5 h-3.5" /> Failed: {agent_activity.failed_tasks}
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Actor / Agent</th>
                <th className="py-2 pr-4 font-medium">Lead</th>
                <th className="py-2 pr-4 font-medium">Activity</th>
                <th className="py-2 font-medium text-right">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {agent_activity.recent_activities.slice(0, 10).map((act) => (
                <tr key={act.id} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-medium text-slate-800 whitespace-nowrap">{act.actor}</td>
                  <td className="py-2.5 pr-4 whitespace-nowrap">
                    <Link href={`/leads/${act.lead_id}`} className="text-blue-600 hover:underline font-mono">
                      {act.lead_id}
                    </Link>
                  </td>
                  <td className="py-2.5 pr-4 text-slate-600">{act.description}</td>
                  <td className="py-2.5 text-slate-400 text-right whitespace-nowrap font-mono">
                    {act.created_at.slice(0, 19).replace("T", " ")}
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
