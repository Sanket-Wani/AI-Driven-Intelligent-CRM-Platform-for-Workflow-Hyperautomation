"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  BarChart3,
  Bot,
  ChevronLeft,
  ChevronRight,
  Database,
  FlaskConical,
  LayoutDashboard,
  MessageSquare,
  RotateCcw,
  Settings,
  Sparkles,
  Target,
  Users,
} from "lucide-react";
import { apiFetch } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Overview Dashboard", icon: LayoutDashboard },
  { href: "/leads", label: "Leads", icon: Users },
  { href: "/conversations", label: "Conversations", icon: MessageSquare },
  { href: "/agents", label: "AI Agents", icon: Bot },
  { href: "/scoring", label: "Predictive Lead Scoring", icon: Target },
  { href: "/research", label: "Research & Experiments", icon: FlaskConical },
  { href: "/analytics", label: "Analytics & Reports", icon: BarChart3 },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [collapsed, setCollapsed] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [toast, setToast] = useState<{ type: "ok" | "err"; text: string } | null>(null);

  const showToast = (type: "ok" | "err", text: string) => {
    setToast({ type, text });
    setTimeout(() => setToast(null), 4000);
  };

  const handleResetDemo = async () => {
    setBusyAction("reset");
    try {
      await apiFetch("/api/demo/reset", { method: "POST" });
      showToast("ok", "Demo database reset to deterministic seed (Seed 42).");
      router.refresh();
      window.dispatchEvent(new Event("crm-demo-updated"));
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Failed to reset demo data");
    } finally {
      setBusyAction(null);
    }
  };

  const handleLoadSampleScenario = async () => {
    setBusyAction("scenario");
    try {
      await apiFetch("/api/demo/load-sample-scenario", { method: "POST" });
      showToast("ok", "Sample showcase scenario loaded (ML benchmarks, experiments & agent runs updated).");
      router.refresh();
      window.dispatchEvent(new Event("crm-demo-updated"));
    } catch (err) {
      showToast("err", err instanceof Error ? err.message : "Failed to load sample scenario");
    } finally {
      setBusyAction(null);
    }
  };

  const activeItem =
    NAV_ITEMS.find((item) =>
      item.href === "/" ? pathname === "/" : pathname === item.href || pathname.startsWith(item.href + "/")
    ) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Fixed Collapsible Left Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 flex flex-col border-r border-slate-200 bg-white transition-all duration-200 ${
          collapsed ? "w-16" : "w-64"
        }`}
      >
        <div className="h-14 flex items-center justify-between px-3.5 border-b border-slate-200">
          {!collapsed && (
            <div className="flex items-center gap-2 overflow-hidden">
              <div className="w-7 h-7 rounded bg-blue-600 flex items-center justify-center text-white shrink-0">
                <Activity className="w-4 h-4" />
              </div>
              <div className="leading-tight truncate">
                <span className="text-sm font-semibold text-slate-900 block truncate">HyperCRM Lab</span>
                <span className="text-[11px] text-slate-500 block truncate">AI Workflow Research</span>
              </div>
            </div>
          )}
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className="p-1.5 rounded border border-slate-200 text-slate-500 hover:text-slate-900 hover:bg-slate-50 ml-auto"
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
        </div>

        <nav className="flex-1 py-3 px-2 space-y-0.5 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive =
              item.href === "/"
                ? pathname === "/"
                : pathname === item.href || pathname.startsWith(item.href + "/");
            return (
              <Link
                key={item.href}
                href={item.href}
                title={collapsed ? item.label : undefined}
                className={`flex items-center gap-2.5 px-2.5 py-2 rounded-md text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-blue-50 text-blue-700 border border-blue-200/80"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 border border-transparent"
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? "text-blue-600" : "text-slate-400"}`} />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </Link>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="p-3 border-t border-slate-200 bg-slate-50/70 text-[11px] text-slate-500 space-y-1">
            <div className="flex items-center gap-1.5 font-medium text-slate-700">
              <Database className="w-3.5 h-3.5 text-blue-600" />
              <span>Local SQLite &amp; ML</span>
            </div>
            <p className="leading-snug">
              Academic demonstration prototype. No external APIs or production credentials.
            </p>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <div className={`flex-1 flex flex-col min-w-0 transition-all duration-200 ${collapsed ? "pl-16" : "pl-64"}`}>
        {/* Top Header */}
        <header className="sticky top-0 z-20 h-14 bg-white border-b border-slate-200 px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <h1 className="text-base font-semibold text-slate-900 truncate">{activeItem.label}</h1>
            <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200 shrink-0">
              <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
              DEMO MODE · Synthetic Data &amp; Local ML (Seed 42)
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleLoadSampleScenario}
              disabled={busyAction !== null}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium border border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {busyAction === "scenario" ? "Loading Scenario..." : "Load Sample Scenario"}
            </button>
            <button
              type="button"
              onClick={handleResetDemo}
              disabled={busyAction !== null}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {busyAction === "reset" ? "Resetting..." : "Reset Demo Data"}
            </button>
          </div>
        </header>

        {toast && (
          <div
            className={`mx-6 mt-4 px-4 py-2.5 rounded-md border text-xs font-medium flex items-center justify-between ${
              toast.type === "ok"
                ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                : "bg-rose-50 border-rose-200 text-rose-800"
            }`}
          >
            <span>{toast.text}</span>
            <button type="button" onClick={() => setToast(null)} className="ml-4 underline">
              Dismiss
            </button>
          </div>
        )}

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
