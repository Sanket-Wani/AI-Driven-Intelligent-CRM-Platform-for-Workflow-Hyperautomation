import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "HyperCRM Lab — AI-Driven Intelligent CRM Platform",
  description:
    "Academic demonstration of predictive lead scoring, controlled correlation sensitivity, and multi-agent workflow hyperautomation.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
