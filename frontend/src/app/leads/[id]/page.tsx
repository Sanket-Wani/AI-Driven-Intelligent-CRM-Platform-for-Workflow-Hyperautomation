"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  ArrowLeft,
  Bot,
  Building2,
  CheckCircle2,
  Mail,
  MessageSquare,
  Phone,
  Play,
  Sparkles,
  Target,
} from "lucide-react";
import {
  apiFetch,
  PIPELINE_STAGES,
  PRIORITY_COLORS,
  SENTIMENT_COLORS,
} from "@/lib/api";

interface LeadDetailResponse {
  lead: {
    lead_id: string;
    full_name: string;
    company: string;
    email: string;
    phone: string;
    industry: string;
    country: string;
    city: string;
    lead_source: string;
    company_size: string;
    website_visits: number;
    page_views: number;
    time_on_website: number;
    email_engagement: number;
    previous_interactions: number;
    lead_status: string;
    pipeline_stage: string;
    conversion_status: string;
    assigned_sales_rep: string;
    created_date: string;
    verification_status: string;
    missing_fields: string[];
    communication_history: Array<{ date: string; channel: string; summary: string; outcome: string }>;
    conversion_probability: number;
    lead_priority: string;
    predicted_conversion: boolean;
  };
  activities: Array<{
    id: number;
    activity_type: string;
    description: string;
    actor: string;
    created_at: string;
  }>;
  conversations: Array<{
    conversation_id: string;
    conversation_date: string;
    channel: string;
    sentiment_label: string;
    polarity_score: number;
    summary: string;
  }>;
  sentiment_history: Array<{
    conversation_id: string;
    date: string;
    sentiment: string;
    polarity_score: number;
  }>;
  ai_recommendations: string[];
  agent_activities: Array<{
    id: number;
    activity_type: string;
    description: string;
    actor: string;
    created_at: string;
  }>;
}

export default function LeadDetailPage() {
  const params = useParams<{ id: string }>();
  const leadId = params.id;

  const [detail, setDetail] = useState<LeadDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadDetail = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<LeadDetailResponse>(`/api/leads/${leadId}`);
      setDetail(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load lead detail");
    } finally {
      setLoading(false);
    }
  }, [leadId]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  const handleStageChange = async (newStage: string) => {
    setBusy("stage");
    try {
      await apiFetch(`/api/leads/${leadId}/stage`, {
        method: "PATCH",
        body: JSON.stringify({ pipeline_stage: newStage }),
      });
      setNotice(`Pipeline stage updated to "${newStage}". Dashboard metrics synchronized.`);
      await loadDetail();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update stage");
    } finally {
      setBusy(null);
    }
  };

  const handleRunAgentForLead = async () => {
    setBusy("agent");
    try {
      const res = await apiFetch<{ run_id: string; status: string }>("/api/agents/run", {
        method: "POST",
        body: JSON.stringify({ lead_id: leadId, discover_new_lead: false, simulate_failure: false }),
      });
      setNotice(`Simulated DAG workflow ${res.run_id} finished (${res.status}). Lead re-scored with XGBoost.`);
      await loadDetail();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run agent workflow");
    } finally {
      setBusy(null);
    }
  };

  if (loading && !detail) {
    return <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">Loading lead profile...</div>;
  }

  if (error || !detail) {
    return (
      <div className="p-6 bg-white border border-rose-200 rounded-md text-xs text-rose-700">
        {error || "Lead not found."}
        <Link href="/leads" className="ml-3 underline text-blue-600">
          Back to Leads
        </Link>
      </div>
    );
  }

  const { lead, activities, conversations, sentiment_history, ai_recommendations, agent_activities } = detail;
  const probPct = (lead.conversion_probability * 100).toFixed(1);

  return (
    <div className="space-y-6">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-white border border-slate-200 rounded-md p-4">
        <div className="flex items-center gap-3">
          <Link
            href="/leads"
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 text-xs text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Leads
          </Link>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900">{lead.full_name}</h2>
              <span className="font-mono text-xs px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                {lead.lead_id}
              </span>
              <span className="text-xs px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                Synthetic Lead
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              {lead.company} · {lead.industry} · Assigned to {lead.assigned_sales_rep}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-xs text-slate-500">Pipeline Stage:</span>
            <select
              value={lead.pipeline_stage}
              disabled={busy !== null}
              onChange={(e) => handleStageChange(e.target.value)}
              className="px-2.5 py-1.5 text-xs font-medium border border-slate-300 rounded-md bg-white focus:border-blue-500"
            >
              {PIPELINE_STAGES.map((stage) => (
                <option key={stage} value={stage}>
                  {stage}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            onClick={handleRunAgentForLead}
            disabled={busy !== null}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {busy === "agent" ? "Running Agents..." : "Run Agent Workflow"}
          </button>
        </div>
      </div>

      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-emerald-50 border border-emerald-200 text-xs text-emerald-800">
          {notice}
        </div>
      )}

      {/* Grid: Profile + Predictive Score + AI Recommendations */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* 1. Personal & Company Info */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Building2 className="w-4 h-4 text-blue-600" /> Personal &amp; Company Profile
          </h3>
          <dl className="grid grid-cols-2 gap-y-2 text-xs">
            <dt className="text-slate-500">Email</dt>
            <dd className="text-slate-900 truncate flex items-center gap-1">
              <Mail className="w-3 h-3 text-slate-400 shrink-0" />
              {lead.email || <span className="text-rose-600">Missing</span>}
            </dd>
            <dt className="text-slate-500">Phone</dt>
            <dd className="text-slate-900 flex items-center gap-1">
              <Phone className="w-3 h-3 text-slate-400 shrink-0" />
              {lead.phone || <span className="text-rose-600">Missing</span>}
            </dd>
            <dt className="text-slate-500">Location</dt>
            <dd className="text-slate-900">{lead.city}, {lead.country}</dd>
            <dt className="text-slate-500">Company Size</dt>
            <dd className="text-slate-900">{lead.company_size} employees</dd>
            <dt className="text-slate-500">Lead Source</dt>
            <dd className="text-slate-900">{lead.lead_source}</dd>
            <dt className="text-slate-500">Verification</dt>
            <dd className="text-slate-900">{lead.verification_status}</dd>
            <dt className="text-slate-500">Website Visits</dt>
            <dd className="font-mono text-slate-900">{lead.website_visits}</dd>
            <dt className="text-slate-500">Page Views</dt>
            <dd className="font-mono text-slate-900">{lead.page_views}</dd>
            <dt className="text-slate-500">Time on Site</dt>
            <dd className="font-mono text-slate-900">{lead.time_on_website}s</dd>
            <dt className="text-slate-500">Email Engagement</dt>
            <dd className="font-mono text-slate-900">{(lead.email_engagement * 100).toFixed(0)}%</dd>
          </dl>
        </div>

        {/* 5. Predictive Conversion Score */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <Target className="w-4 h-4 text-blue-600" /> Predictive Conversion Score
            </h3>
            <span
              className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                PRIORITY_COLORS[lead.lead_priority] || PRIORITY_COLORS.Medium
              }`}
            >
              {lead.lead_priority} Priority
            </span>
          </div>

          <div>
            <div className="flex items-baseline justify-between mb-1.5">
              <span className="text-3xl font-semibold text-slate-900 tabular-nums">{probPct}%</span>
              <span className="text-xs text-slate-500">
                Predicted: <strong>{lead.predicted_conversion ? "Likely Convert" : "Unlikely"}</strong>
              </span>
            </div>
            <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-600 rounded-full transition-all"
                style={{ width: `${Math.min(100, Math.max(2, Number(probPct)))}%` }}
              />
            </div>
          </div>

          <div className="p-3 rounded bg-slate-50 border border-slate-200 text-[11px] text-slate-600 space-y-1">
            <div className="font-medium text-slate-800">Model Provenance</div>
            <div>Computed live by local XGBoost (`n_estimators=200, max_depth=6, lr=0.1`).</div>
            <div>Current CRM Status: <strong>{lead.lead_status}</strong> · {lead.conversion_status}</div>
          </div>
        </div>

        {/* 6. AI-Generated Recommendations (Simulated) */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-blue-600" /> AI Recommendations (Simulated)
          </h3>
          <ul className="space-y-2">
            {ai_recommendations.map((rec, i) => (
              <li
                key={i}
                className="flex items-start gap-2 text-xs text-slate-700 bg-slate-50 border border-slate-200/80 rounded p-2.5"
              >
                <CheckCircle2 className="w-3.5 h-3.5 text-blue-600 shrink-0 mt-0.5" />
                <span>{rec}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Sentiment History & Communication History */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-3">
            <MessageSquare className="w-4 h-4 text-blue-600" /> Sentiment History &amp; Simulated Conversations
          </h3>
          {conversations.length === 0 ? (
            <p className="text-xs text-slate-500 py-4">
              No simulated conversations linked yet. Click &ldquo;Run Agent Workflow&rdquo; above to simulate Voice Agent outreach.
            </p>
          ) : (
            <div className="space-y-2.5">
              {conversations.map((c) => (
                <Link
                  key={c.conversation_id}
                  href={`/conversations/${c.conversation_id}`}
                  className="block p-3 rounded border border-slate-200 hover:border-blue-400 transition-colors"
                >
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="font-mono font-medium text-blue-600">{c.conversation_id}</span>
                    <div className="flex items-center gap-2">
                      <span
                        className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                          SENTIMENT_COLORS[c.sentiment_label] || SENTIMENT_COLORS.Neutral
                        }`}
                      >
                        {c.sentiment_label} ({c.polarity_score >= 0 ? "+" : ""}
                        {c.polarity_score.toFixed(2)})
                      </span>
                      <span className="text-slate-400">{c.conversation_date}</span>
                    </div>
                  </div>
                  <p className="text-xs text-slate-600">{c.summary}</p>
                </Link>
              ))}
              {sentiment_history.length > 0 && (
                <div className="text-[11px] text-slate-400 pt-1">
                  All transcripts and polarity scores are simulated locally.
                </div>
              )}
            </div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Communication History</h3>
          <div className="space-y-2">
            {lead.communication_history.map((entry, idx) => (
              <div key={idx} className="p-3 rounded border border-slate-200 bg-slate-50/50 text-xs">
                <div className="flex items-center justify-between font-medium text-slate-800 mb-0.5">
                  <span>{entry.channel}</span>
                  <span className="font-mono text-[11px] text-slate-500">{entry.date}</span>
                </div>
                <p className="text-slate-600">{entry.summary}</p>
                <span className="inline-block mt-1 text-[11px] text-slate-500">Outcome: {entry.outcome}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Activity Timeline & Associated Agent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Lead Activity Timeline</h3>
          <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
            {activities.length === 0 ? (
              <p className="text-xs text-slate-400">No activities recorded yet.</p>
            ) : (
              activities.map((a) => (
                <div key={a.id} className="p-2.5 border-l-2 border-blue-500 bg-slate-50 text-xs">
                  <div className="flex items-center justify-between text-[11px] text-slate-500 mb-0.5">
                    <span className="font-semibold text-slate-700">{a.activity_type} · {a.actor}</span>
                    <span className="font-mono">{a.created_at.slice(0, 19).replace("T", " ")}</span>
                  </div>
                  <p className="text-slate-700">{a.description}</p>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-3">
            <Bot className="w-4 h-4 text-blue-600" /> Associated AI Agent Activity
          </h3>
          <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
            {agent_activities.length === 0 ? (
              <p className="text-xs text-slate-400">
                No agent actions executed on this lead yet. Trigger the simulated workflow above.
              </p>
            ) : (
              agent_activities.map((a) => (
                <div key={a.id} className="p-2.5 rounded border border-slate-200 text-xs">
                  <div className="flex items-center justify-between text-[11px] mb-0.5">
                    <span className="font-semibold text-blue-700">{a.actor}</span>
                    <span className="font-mono text-slate-400">{a.created_at.slice(0, 19).replace("T", " ")}</span>
                  </div>
                  <p className="text-slate-700">{a.description}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
