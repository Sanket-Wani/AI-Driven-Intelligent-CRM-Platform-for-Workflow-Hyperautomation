"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, AlertTriangle, CheckCircle2, Clock, MessageSquare, UserCheck } from "lucide-react";
import { apiFetch, SENTIMENT_COLORS } from "@/lib/api";

interface ConversationDetail {
  conversation_id: string;
  lead_id: string;
  lead_name: string;
  lead_company: string;
  lead_industry: string;
  lead_stage: string;
  lead_score: number;
  sales_rep: string;
  conversation_date: string;
  duration_minutes: number;
  channel: string;
  transcript: Array<{ speaker: string; role: string; text: string; timestamp: string }>;
  sentiment_label: string;
  polarity_score: number;
  summary: string;
  key_points: string[];
  buying_intent: string;
  buying_signals: string[];
  objections: string[];
  follow_up_recommendations: string[];
  is_simulated: boolean;
}

export default function ConversationDetailPage() {
  const params = useParams<{ id: string }>();
  const [conv, setConv] = useState<ConversationDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<ConversationDetail>(`/api/conversations/${params.id}`)
      .then(setConv)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load conversation"))
      .finally(() => setLoading(false));
  }, [params.id]);

  if (loading) {
    return <div className="p-6 bg-white border border-slate-200 rounded-md text-xs text-slate-500">Loading conversation...</div>;
  }

  if (error || !conv) {
    return (
      <div className="p-6 bg-white border border-rose-200 rounded-md text-xs text-rose-700">
        {error || "Conversation not found."}
        <Link href="/conversations" className="ml-3 underline text-blue-600">
          Back to Conversations
        </Link>
      </div>
    );
  }

  // Polarity meter normalized from [-1, 1] -> [0%, 100%]
  const polarityPct = Math.max(0, Math.min(100, ((conv.polarity_score + 1) / 2) * 100));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white border border-slate-200 rounded-md p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            href="/conversations"
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 text-xs text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Conversations
          </Link>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900">{conv.conversation_id}</h2>
              <span className="px-2 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800 text-[11px] font-medium">
                Simulated Transcript &amp; Sentiment
              </span>
              <span
                className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                  SENTIMENT_COLORS[conv.sentiment_label] || SENTIMENT_COLORS.Neutral
                }`}
              >
                {conv.sentiment_label}
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              Lead:{" "}
              <Link href={`/leads/${conv.lead_id}`} className="text-blue-600 hover:underline font-medium">
                {conv.lead_name} ({conv.lead_company})
              </Link>{" "}
              · Rep: {conv.sales_rep} · {conv.channel}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1">
            <Clock className="w-3.5 h-3.5 text-slate-400" /> {conv.duration_minutes} mins
          </span>
          <span className="font-mono">{conv.conversation_date}</span>
        </div>
      </div>

      {/* Sentiment Polarity & Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Sentiment &amp; Polarity Score</h3>
          <div className="flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono text-slate-900">
              {conv.polarity_score >= 0 ? "+" : ""}
              {conv.polarity_score.toFixed(3)}
            </span>
            <span className="text-xs text-slate-500">Range [-1.0, +1.0]</span>
          </div>
          <div className="h-2.5 w-full bg-slate-100 rounded-full relative overflow-hidden">
            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-400 z-10" />
            <div
              className={`h-full rounded-full ${
                conv.polarity_score >= 0.2 ? "bg-emerald-500" : conv.polarity_score <= -0.2 ? "bg-rose-500" : "bg-slate-400"
              }`}
              style={{ width: `${polarityPct}%` }}
            />
          </div>
          <div className="text-xs text-slate-600 pt-1">
            Buying Intent: <strong>{conv.buying_intent}</strong>
          </div>
        </div>

        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-md p-5 space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">Conversation Summary &amp; Key Discussion Points</h3>
          <p className="text-xs text-slate-700 leading-relaxed">{conv.summary}</p>
          <ul className="list-disc pl-4 space-y-1 text-xs text-slate-600 pt-1">
            {conv.key_points.map((pt, i) => (
              <li key={i}>{pt}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Transcript + Signals / Objections / Recommendations */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-md p-5">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5 mb-4">
            <MessageSquare className="w-4 h-4 text-blue-600" /> Full Simulated Transcript
          </h3>
          <div className="space-y-3">
            {conv.transcript.map((turn, idx) => (
              <div
                key={idx}
                className={`p-3 rounded-md border text-xs ${
                  turn.role === "rep"
                    ? "bg-slate-50 border-slate-200 mr-8"
                    : "bg-blue-50/50 border-blue-200 ml-8"
                }`}
              >
                <div className="flex items-center justify-between text-[11px] font-medium mb-1">
                  <span className={turn.role === "rep" ? "text-slate-700" : "text-blue-700"}>{turn.speaker}</span>
                  <span className="font-mono text-slate-400">{turn.timestamp}</span>
                </div>
                <p className="text-slate-800 leading-relaxed">{turn.text}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-4">
          <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2">
            <h4 className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" /> Detected Buying Signals
            </h4>
            {conv.buying_signals.length === 0 ? (
              <p className="text-xs text-slate-400">No positive buying signals detected.</p>
            ) : (
              <ul className="space-y-1.5 text-xs text-slate-700">
                {conv.buying_signals.map((s, i) => (
                  <li key={i} className="bg-emerald-50/70 border border-emerald-200 rounded px-2.5 py-1.5">
                    {s}
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2">
            <h4 className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4 text-amber-600" /> Customer Objections
            </h4>
            {conv.objections.length === 0 ? (
              <p className="text-xs text-slate-400">No objections raised.</p>
            ) : (
              <ul className="space-y-1.5 text-xs text-slate-700">
                {conv.objections.map((o, i) => (
                  <li key={i} className="bg-amber-50/70 border border-amber-200 rounded px-2.5 py-1.5">
                    {o}
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2">
            <h4 className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
              <UserCheck className="w-4 h-4 text-blue-600" /> Follow-up Recommendations
            </h4>
            <ul className="space-y-1.5 text-xs text-slate-700">
              {conv.follow_up_recommendations.map((r, i) => (
                <li key={i} className="bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                  {r}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
