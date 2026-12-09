/** Typed client helper for local FastAPI endpoints. */

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const errData = await res.json();
      if (errData?.detail) {
        message = typeof errData.detail === "string" ? errData.detail : JSON.stringify(errData.detail);
      }
    } catch {
      // Fallback to status text
      message = res.statusText || message;
    }
    throw new Error(message);
  }

  return res.json() as Promise<T>;
}

export function formatPct(val: number, digits = 1): string {
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatNum(val: number, digits = 4): string {
  return Number(val).toFixed(digits);
}

export const PIPELINE_STAGES = [
  "Lead Discovery",
  "Verification",
  "Contact",
  "Nurturing",
  "Conversion",
  "Onboarding",
] as const;

export const LEAD_STATUSES = [
  "New",
  "Contacted",
  "Qualified",
  "Nurturing",
  "Converted",
  "Lost",
] as const;

export const SENTIMENT_COLORS: Record<string, string> = {
  Positive: "bg-emerald-50 text-emerald-700 border-emerald-200",
  Neutral: "bg-slate-100 text-slate-700 border-slate-200",
  Negative: "bg-amber-50 text-amber-700 border-amber-200",
  Frustrated: "bg-orange-50 text-orange-700 border-orange-200",
  Angry: "bg-rose-50 text-rose-700 border-rose-200",
};

export const PRIORITY_COLORS: Record<string, string> = {
  High: "bg-emerald-50 text-emerald-700 border-emerald-200",
  Medium: "bg-amber-50 text-amber-700 border-amber-200",
  Low: "bg-slate-100 text-slate-600 border-slate-200",
};
