"use client";

import React, { useState } from "react";
import { HelpCircle } from "lucide-react";

const GLOSSARY: Record<string, string> = {
  "AUC-ROC":
    "Area Under the Receiver Operating Characteristic Curve (0.5 = random guess, 1.0 = perfect separation between converted and non-converted leads).",
  "Pearson correlation":
    "Linear correlation strength r between -1 and +1 measuring how strongly conversational sentiment aligns with conversion.",
  "Stratified K-Fold":
    "Cross-validation splitting the dataset into K equal folds while preserving the exact positive/negative conversion ratio in every fold.",
  "p-value":
    "Probability of observing the measured fold-level AUC-ROC improvement by chance under the null hypothesis of zero improvement.",
  "Bonferroni correction":
    "Multiple-testing adjustment dividing alpha (0.05) by 7 correlation tests: alpha' = 0.05 / 7 = 0.0071. Only p < 0.0071 is significant.",
  "Feature ablation":
    "Systematically removing one feature group at a time (sentiment, behavioral, communication) to measure its incremental AUC-ROC contribution.",
  "Sentiment polarity":
    "Continuous sentiment score from -1.0 (strongly negative/angry) to +1.0 (strongly positive) mapped across the 5 sentiment categories.",
};

export function TooltipInfo({ term, customText }: { term: string; customText?: string }) {
  const [open, setOpen] = useState(false);
  const text = customText || GLOSSARY[term] || term;

  return (
    <span
      className="relative inline-flex items-center ml-1 align-middle"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label={`Explain ${term}`}
        className="text-slate-400 hover:text-blue-600 focus:outline-none"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span className="absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-1.5 w-64 rounded-md border border-slate-200 bg-slate-900 px-2.5 py-2 text-[11px] font-normal leading-relaxed text-white shadow-lg pointer-events-none">
          <span className="font-semibold block text-blue-300 mb-0.5">{term}</span>
          {text}
        </span>
      )}
    </span>
  );
}
