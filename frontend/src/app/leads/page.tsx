"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  Edit3,
  Eye,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import {
  apiFetch,
  LEAD_STATUSES,
  PIPELINE_STAGES,
  PRIORITY_COLORS,
} from "@/lib/api";

interface LeadRecord {
  id: number;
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
  conversion_probability: number;
  lead_priority: string;
  predicted_conversion: boolean;
}

interface LeadsResponse {
  items: LeadRecord[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  facets: {
    sources: string[];
    industries: string[];
    stages: string[];
  };
}

const EMPTY_FORM = {
  full_name: "",
  company: "",
  email: "",
  phone: "",
  industry: "Technology",
  country: "United States",
  city: "San Francisco",
  lead_source: "Organic Search",
  company_size: "51-200",
  website_visits: 4,
  page_views: 9,
  time_on_website: 540,
  email_engagement: 0.55,
  previous_interactions: 2,
  lead_status: "New",
  pipeline_stage: "Lead Discovery",
  conversion_status: "Not Converted",
  assigned_sales_rep: "Maya Lin",
};

function LeadsPageInner() {
  const searchParams = useSearchParams();
  const initialStage = searchParams.get("stage") || "";

  const [data, setData] = useState<LeadsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [stageFilter, setStageFilter] = useState(initialStage);
  const [sourceFilter, setSourceFilter] = useState("");
  const [priorityFilter, setPriorityFilter] = useState("");
  const [sortBy, setSortBy] = useState("created_date");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);

  const [modalMode, setModalMode] = useState<"add" | "edit" | null>(null);
  const [editingLeadId, setEditingLeadId] = useState<string | null>(null);
  const [form, setForm] = useState(EMPTY_FORM);
  const [saving, setSaving] = useState(false);

  const fetchLeads = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const qs = new URLSearchParams({
        page: String(page),
        page_size: "15",
        sort_by: sortBy,
        sort_dir: sortDir,
      });
      if (search.trim()) qs.set("search", search.trim());
      if (statusFilter) qs.set("status", statusFilter);
      if (stageFilter) qs.set("stage", stageFilter);
      if (sourceFilter) qs.set("source", sourceFilter);
      if (priorityFilter) qs.set("priority", priorityFilter);

      const res = await apiFetch<LeadsResponse>(`/api/leads?${qs.toString()}`);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load leads");
    } finally {
      setLoading(false);
    }
  }, [page, sortBy, sortDir, search, statusFilter, stageFilter, sourceFilter, priorityFilter]);

  useEffect(() => {
    fetchLeads();
  }, [fetchLeads]);

  useEffect(() => {
    const onDemoUpdated = () => fetchLeads();
    window.addEventListener("crm-demo-updated", onDemoUpdated);
    return () => window.removeEventListener("crm-demo-updated", onDemoUpdated);
  }, [fetchLeads]);

  const openAddModal = () => {
    setForm(EMPTY_FORM);
    setEditingLeadId(null);
    setModalMode("add");
  };

  const openEditModal = (lead: LeadRecord) => {
    setForm({
      full_name: lead.full_name,
      company: lead.company,
      email: lead.email,
      phone: lead.phone,
      industry: lead.industry,
      country: lead.country,
      city: lead.city,
      lead_source: lead.lead_source,
      company_size: lead.company_size,
      website_visits: lead.website_visits,
      page_views: lead.page_views,
      time_on_website: lead.time_on_website,
      email_engagement: lead.email_engagement,
      previous_interactions: lead.previous_interactions,
      lead_status: lead.lead_status,
      pipeline_stage: lead.pipeline_stage,
      conversion_status: lead.conversion_status,
      assigned_sales_rep: lead.assigned_sales_rep,
    });
    setEditingLeadId(lead.lead_id);
    setModalMode("edit");
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      if (modalMode === "add") {
        await apiFetch("/api/leads", { method: "POST", body: JSON.stringify(form) });
      } else if (modalMode === "edit" && editingLeadId) {
        await apiFetch(`/api/leads/${editingLeadId}`, { method: "PUT", body: JSON.stringify(form) });
      }
      setModalMode(null);
      await fetchLeads();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save lead");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (leadId: string) => {
    if (!window.confirm(`Delete synthetic lead ${leadId}?`)) return;
    try {
      await apiFetch(`/api/leads/${leadId}`, { method: "DELETE" });
      await fetchLeads();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete lead");
    }
  };

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
    setPage(1);
  };

  return (
    <div className="space-y-4">
      {/* Header Toolbar */}
      <div className="bg-white border border-slate-200 rounded-md p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">B2B Lead Management (Synthetic Demo Records)</h2>
          <p className="text-xs text-slate-500">
            Showing {data?.total ?? 0} synthetic leads scored continuously by the local XGBoost model.
          </p>
        </div>
        <button
          type="button"
          onClick={openAddModal}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium bg-blue-600 text-white hover:bg-blue-700"
        >
          <Plus className="w-4 h-4" /> Add Lead
        </button>
      </div>

      {/* Filters & Search */}
      <div className="bg-white border border-slate-200 rounded-md p-3 flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-4 h-4 text-slate-400 absolute left-2.5 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search ID, name, company, email..."
            className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-blue-500"
          />
        </div>

        <select
          value={stageFilter}
          onChange={(e) => {
            setStageFilter(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-md bg-white"
        >
          <option value="">All Pipeline Stages</option>
          {PIPELINE_STAGES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        <select
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-md bg-white"
        >
          <option value="">All Statuses</option>
          {LEAD_STATUSES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        <select
          value={sourceFilter}
          onChange={(e) => {
            setSourceFilter(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-md bg-white"
        >
          <option value="">All Sources</option>
          {(data?.facets.sources || []).map((src) => (
            <option key={src} value={src}>
              {src}
            </option>
          ))}
        </select>

        <select
          value={priorityFilter}
          onChange={(e) => {
            setPriorityFilter(e.target.value);
            setPage(1);
          }}
          className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-md bg-white"
        >
          <option value="">All Priorities</option>
          <option value="High">High Priority</option>
          <option value="Medium">Medium Priority</option>
          <option value="Low">Low Priority</option>
        </select>
      </div>

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-700">{error}</div>
      )}

      {/* Leads Table */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2.5 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort("lead_id")} className="inline-flex items-center gap-1">
                    ID <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort("full_name")} className="inline-flex items-center gap-1">
                    Lead &amp; Company <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium">Industry &amp; Source</th>
                <th className="py-2.5 px-3 font-medium">Pipeline Stage</th>
                <th className="py-2.5 px-3 font-medium">Status</th>
                <th className="py-2.5 px-3 font-medium">
                  <button
                    type="button"
                    onClick={() => toggleSort("conversion_probability")}
                    className="inline-flex items-center gap-1"
                  >
                    XGBoost Score <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort("created_date")} className="inline-flex items-center gap-1">
                    Created <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {loading && !data ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    Loading synthetic leads...
                  </td>
                </tr>
              ) : (data?.items || []).length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    No leads match your current filters.
                  </td>
                </tr>
              ) : (
                data?.items.map((lead) => (
                  <tr key={lead.lead_id} className="hover:bg-slate-50/80">
                    <td className="py-2.5 px-3 font-mono text-slate-700 whitespace-nowrap">
                      <Link href={`/leads/${lead.lead_id}`} className="text-blue-600 hover:underline font-medium">
                        {lead.lead_id}
                      </Link>
                    </td>
                    <td className="py-2.5 px-3">
                      <Link href={`/leads/${lead.lead_id}`} className="font-medium text-slate-900 hover:text-blue-600 block">
                        {lead.full_name}
                      </Link>
                      <span className="text-[11px] text-slate-500">
                        {lead.company} · {lead.city}, {lead.country}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-slate-600">
                      <div>{lead.industry}</div>
                      <div className="text-[11px] text-slate-400">{lead.lead_source}</div>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200 text-[11px]">
                        {lead.pipeline_stage}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span
                        className={`px-2 py-0.5 rounded border text-[11px] font-medium ${
                          lead.conversion_status === "Converted"
                            ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                            : "bg-slate-50 text-slate-700 border-slate-200"
                        }`}
                      >
                        {lead.lead_status}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <div className="flex items-center gap-2">
                        <span className="font-mono font-semibold text-slate-900">
                          {(lead.conversion_probability * 100).toFixed(1)}%
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded border text-[10px] font-medium ${
                            PRIORITY_COLORS[lead.lead_priority] || PRIORITY_COLORS.Medium
                          }`}
                        >
                          {lead.lead_priority}
                        </span>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-slate-500 font-mono whitespace-nowrap">{lead.created_date}</td>
                    <td className="py-2.5 px-3 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1">
                        <Link
                          href={`/leads/${lead.lead_id}`}
                          className="p-1.5 rounded hover:bg-slate-100 text-slate-500 hover:text-blue-600"
                          title="Inspect lead detail"
                        >
                          <Eye className="w-3.5 h-3.5" />
                        </Link>
                        <button
                          type="button"
                          onClick={() => openEditModal(lead)}
                          className="p-1.5 rounded hover:bg-slate-100 text-slate-500 hover:text-slate-900"
                          title="Edit lead"
                        >
                          <Edit3 className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(lead.lead_id)}
                          className="p-1.5 rounded hover:bg-rose-50 text-slate-500 hover:text-rose-600"
                          title="Delete lead"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {data && (
          <div className="px-4 py-3 border-t border-slate-200 bg-slate-50/50 flex items-center justify-between text-xs text-slate-600">
            <span>
              Page {data.page} of {data.total_pages} ({data.total} total leads)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronLeft className="w-3.5 h-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40"
              >
                Next <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Add / Edit Lead Modal */}
      {modalMode && (
        <div className="fixed inset-0 z-50 bg-slate-900/40 flex items-center justify-center p-4">
          <div className="bg-white border border-slate-200 rounded-md w-full max-w-2xl max-h-[90vh] overflow-y-auto shadow-lg">
            <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                {modalMode === "add" ? "Add Synthetic B2B Lead" : `Edit Lead ${editingLeadId}`}
              </h3>
              <button type="button" onClick={() => setModalMode(null)} className="text-slate-400 hover:text-slate-700">
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleSave} className="p-5 space-y-4 text-xs">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Full Name *</label>
                  <input
                    required
                    value={form.full_name}
                    onChange={(e) => setForm({ ...form, full_name: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Company *</label>
                  <input
                    required
                    value={form.company}
                    onChange={(e) => setForm({ ...form, company: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Email</label>
                  <input
                    type="email"
                    value={form.email}
                    onChange={(e) => setForm({ ...form, email: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Phone</label>
                  <input
                    value={form.phone}
                    onChange={(e) => setForm({ ...form, phone: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Industry</label>
                  <input
                    value={form.industry}
                    onChange={(e) => setForm({ ...form, industry: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Lead Source</label>
                  <input
                    value={form.lead_source}
                    onChange={(e) => setForm({ ...form, lead_source: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Pipeline Stage</label>
                  <select
                    value={form.pipeline_stage}
                    onChange={(e) => setForm({ ...form, pipeline_stage: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded bg-white"
                  >
                    {PIPELINE_STAGES.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Lead Status</label>
                  <select
                    value={form.lead_status}
                    onChange={(e) => setForm({ ...form, lead_status: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded bg-white"
                  >
                    {LEAD_STATUSES.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Website Visits</label>
                  <input
                    type="number"
                    min={0}
                    value={form.website_visits}
                    onChange={(e) => setForm({ ...form, website_visits: Number(e.target.value) })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Time on Website (sec)</label>
                  <input
                    type="number"
                    min={0}
                    value={form.time_on_website}
                    onChange={(e) => setForm({ ...form, time_on_website: Number(e.target.value) })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Email Engagement (0.0 - 1.0)</label>
                  <input
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    value={form.email_engagement}
                    onChange={(e) => setForm({ ...form, email_engagement: Number(e.target.value) })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Assigned Sales Rep</label>
                  <input
                    value={form.assigned_sales_rep}
                    onChange={(e) => setForm({ ...form, assigned_sales_rep: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-slate-200 rounded"
                  />
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setModalMode(null)}
                  className="px-3 py-1.5 rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={saving}
                  className="px-4 py-1.5 rounded bg-blue-600 text-white font-medium hover:bg-blue-700 disabled:opacity-50"
                >
                  {saving ? "Scoring & Saving..." : "Save & Score Lead"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

export default function LeadsPage() {
  return (
    <React.Suspense fallback={<div className="p-6 text-xs text-slate-500">Loading leads workspace...</div>}>
      <LeadsPageInner />
    </React.Suspense>
  );
}
