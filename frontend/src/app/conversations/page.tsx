"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { MessageSquare, Search } from "lucide-react";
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
import { apiFetch, SENTIMENT_COLORS } from "@/lib/api";
import { TooltipInfo } from "@/components/TooltipInfo";

interface ConversationItem {
  conversation_id: string;
  lead_id: string;
  lead_name: string;
  lead_company: string;
  sales_rep: string;
  conversation_date: string;
  duration_minutes: number;
  channel: string;
  sentiment_label: string;
  polarity_score: number;
  summary: string;
  buying_intent: string;
  is_simulated: boolean;
}

interface ConversationsResponse {
  items: ConversationItem[];
  total: number;
  overall_total: number;
  mean_polarity: number;
  distribution: Array<{
    sentiment: string;
    count: number;
    actual_pct: number;
    paper_target_pct: number;
  }>;
  all_simulated_notice: string;
}

export default function ConversationsPage() {
  const [data, setData] = useState<ConversationsResponse | null>(null);
  const [sentimentFilter, setSentimentFilter] = useState("All");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadConversations = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const qs = new URLSearchParams();
      if (sentimentFilter !== "All") qs.set("sentiment", sentimentFilter);
      if (search.trim()) qs.set("search", search.trim());
      const res = await apiFetch<ConversationsResponse>(`/api/conversations?${qs.toString()}`);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversations");
    } finally {
      setLoading(false);
    }
  }, [sentimentFilter, search]);

  useEffect(() => {
    loadConversations();
    const onDemoUpdated = () => loadConversations();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [loadConversations]);

  return (
    <div className="space-y-6">
      {/* Explicit Simulated Banner */}
      <div className="bg-amber-50 border border-amber-200 rounded-md px-4 py-3 text-xs text-amber-900 flex flex-wrap items-center justify-between gap-2">
        <div>
          <strong>Simulated Conversations:</strong> All {data?.overall_total ?? 50} transcripts, sentiment labels, and
          polarity scores are locally generated demo records — no live telephony, email, or LLM APIs are connected.
        </div>
        <span className="font-mono font-medium">Mean Polarity: {data?.mean_polarity?.toFixed(3) ?? "0.000"}</span>
      </div>

      {/* Sentiment Distribution Chart + Summary Table */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-md p-5">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-slate-900 flex items-center">
              5-Class Sentiment Distribution vs Research Paper Target
              <TooltipInfo term="Sentiment polarity" />
            </h2>
            <p className="text-xs text-slate-500">
              Comparing local simulated CRM conversation distribution against the paper&apos;s 22% / 35% / 20% / 13% / 10% specification
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data?.distribution || []} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="sentiment" tick={{ fontSize: 11, fill: "#334155" }} />
                <YAxis unit="%" tick={{ fontSize: 11, fill: "#64748B" }} />
                <Tooltip contentStyle={{ fontSize: "12px", borderRadius: "6px", borderColor: "#E2E8F0" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="actual_pct" name="Demo Share (%)" fill="#2563EB" radius={[3, 3, 0, 0]} />
                <Bar dataKey="paper_target_pct" name="Paper Spec (%)" fill="#94A3B8" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Sentiment Breakdown</h3>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Category</th>
                <th className="py-2 font-medium text-right">Count</th>
                <th className="py-2 font-medium text-right">Actual</th>
                <th className="py-2 font-medium text-right">Paper</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(data?.distribution || []).map((row) => (
                <tr key={row.sentiment}>
                  <td className="py-2.5">
                    <span
                      className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                        SENTIMENT_COLORS[row.sentiment] || SENTIMENT_COLORS.Neutral
                      }`}
                    >
                      {row.sentiment}
                    </span>
                  </td>
                  <td className="py-2.5 text-right font-mono">{row.count}</td>
                  <td className="py-2.5 text-right font-mono">{row.actual_pct}%</td>
                  <td className="py-2.5 text-right font-mono text-slate-500">{row.paper_target_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Filters & Conversation List */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {["All", "Positive", "Neutral", "Negative", "Frustrated", "Angry"].map((cls) => (
              <button
                key={cls}
                type="button"
                onClick={() => setSentimentFilter(cls)}
                className={`px-2.5 py-1 rounded text-xs font-medium border ${
                  sentimentFilter === cls
                    ? "bg-blue-600 text-white border-blue-600"
                    : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                }`}
              >
                {cls}
              </button>
            ))}
          </div>

          <div className="relative w-64">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search lead, company, summary..."
              className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        {error && <div className="p-4 text-xs text-rose-700 bg-rose-50">{error}</div>}

        <div className="divide-y divide-slate-100">
          {loading && !data ? (
            <div className="p-8 text-center text-xs text-slate-400">Loading simulated conversations...</div>
          ) : (data?.items || []).length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-400">No simulated conversations match this filter.</div>
          ) : (
            data?.items.map((c) => (
              <Link
                key={c.conversation_id}
                href={`/conversations/${c.conversation_id}`}
                className="block p-4 hover:bg-slate-50 transition-colors"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                  <div className="flex items-center gap-2 text-xs">
                    <MessageSquare className="w-3.5 h-3.5 text-blue-600" />
                    <span className="font-mono font-semibold text-blue-600">{c.conversation_id}</span>
                    <span className="font-semibold text-slate-900">{c.lead_name || c.lead_id}</span>
                    <span className="text-slate-500">({c.lead_company})</span>
                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 text-[10px] border border-slate-200">
                      Simulated
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-xs">
                    <span
                      className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                        SENTIMENT_COLORS[c.sentiment_label] || SENTIMENT_COLORS.Neutral
                      }`}
                    >
                      {c.sentiment_label} ({c.polarity_score >= 0 ? "+" : ""}
                      {c.polarity_score.toFixed(2)})
                    </span>
                    <span className="text-slate-400 font-mono">{c.conversation_date}</span>
                  </div>
                </div>
                <p className="text-xs text-slate-600 line-clamp-2">{c.summary}</p>
                <div className="mt-1.5 flex items-center gap-4 text-[11px] text-slate-400">
                  <span>Rep: {c.sales_rep}</span>
                  <span>Channel: {c.channel}</span>
                  <span>Duration: {c.duration_minutes}m</span>
                  <span>Buying Intent: {c.buying_intent}</span>
                </div>
              </Link>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
