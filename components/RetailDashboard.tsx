"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Papa from "papaparse";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { runFullAnalysis, type FullAnalysis } from "@/lib/analysis";
import {
  canonicalizeColumnName,
  parseRawCsvStrings,
  validateRawColumns,
} from "@/lib/preprocessing";
import type { RawRetailRow, SectionId } from "@/lib/types";
import { clusterLabelsMap } from "@/lib/clustering";
import { cn } from "@/lib/cn";
import { predictTier } from "@/lib/classification";
import { predictTotal } from "@/lib/regression";
import { correlationMatrix, summaryStats } from "@/lib/stats";
import { TARGET_NAMES } from "@/lib/types";
import { Button, Card, Input, SectionTitle, Select } from "@/components/ui";

const NAV: { id: SectionId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "statistics", label: "Dataset statistics" },
  { id: "clustering", label: "Clustering" },
  { id: "classification", label: "Classification" },
  { id: "association", label: "Association rules" },
  { id: "regression", label: "Regression" },
  { id: "data", label: "Data & upload" },
];

const CLUSTER_COLORS = ["#34d399", "#22d3ee", "#a78bfa", "#fb7185", "#fbbf24"];

export default function RetailDashboard() {
  const [section, setSection] = useState<SectionId>("overview");
  const [raw, setRaw] = useState<RawRetailRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [tableFilter, setTableFilter] = useState("");

  const [clfForm, setClfForm] = useState({
    age: 35,
    quantity: 2,
    price: 100,
    gender: "Female" as "Male" | "Female",
    category: "Beauty" as "Beauty" | "Clothing" | "Electronics",
  });
  const [regForm, setRegForm] = useState({
    age: 35,
    quantity: 2,
    price: 200,
    gender: "Female" as "Male" | "Female",
    category: "Beauty" as "Beauty" | "Clothing" | "Electronics",
  });
  const [clfPred, setClfPred] = useState<{
    tier: string;
    proba: { tier: string; p: number }[];
  } | null>(null);
  const [regPred, setRegPred] = useState<number | null>(null);

  const loadCsv = useCallback(async (url: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error("Could not load dataset");
      const text = await res.text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      if (parsed.errors.length) {
        throw new Error(parsed.errors[0]?.message ?? "CSV parse error");
      }
      const rows = parseRawCsvStrings(parsed.data);
      setRaw(rows);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Load failed");
      setRaw(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCsv("/data/retail_sales_dataset.csv");
  }, [loadCsv]);

  const analysis: FullAnalysis | null = useMemo(() => {
    if (!raw?.length) return null;
    try {
      return runFullAnalysis(raw);
    } catch (e) {
      console.error(e);
      return null;
    }
  }, [raw]);

  const filteredPreview = useMemo(() => {
    if (!raw) return [];
    const q = tableFilter.trim().toLowerCase();
    if (!q) return raw.slice(0, 25);
    return raw
      .filter((r) =>
        JSON.stringify(r).toLowerCase().includes(q)
      )
      .slice(0, 100);
  }, [raw, tableFilter]);

  const stats = useMemo(
    () => (raw ? summaryStats(raw) : []),
    [raw]
  );
  const corr = useMemo(
    () => (raw ? correlationMatrix(raw) : []),
    [raw]
  );

  const catSpend = useMemo(() => {
    if (!raw) return [];
    const m = new Map<string, { sum: number; n: number }>();
    for (const r of raw) {
      const c = r.Product_Category;
      if (!m.has(c)) m.set(c, { sum: 0, n: 0 });
      const x = m.get(c)!;
      x.sum += r.Total_Amount;
      x.n++;
    }
    return [...m.entries()]
      .map(([name, v]) => ({ name, avg: v.sum / v.n }))
      .sort((a, b) => a.avg - b.avg);
  }, [raw]);

  const genderCounts = useMemo(() => {
    if (!raw) return [];
    const m = new Map<string, number>();
    for (const r of raw) {
      m.set(r.Gender, (m.get(r.Gender) ?? 0) + 1);
    }
    return [...m.entries()].map(([name, value]) => ({ name, value }));
  }, [raw]);

  if (loading && !raw) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <div className="h-10 w-10 animate-spin rounded-full border-2 border-emerald-500/30 border-t-emerald-400" />
      </div>
    );
  }

  if (error && !raw) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-4 p-8">
        <p className="text-red-400">{error}</p>
        <Button onClick={() => loadCsv("/data/retail_sales_dataset.csv")}>
          Retry
        </Button>
      </div>
    );
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-[1600px] flex-col gap-6 px-4 pb-20 pt-6 md:flex-row md:px-8 md:pb-10">
      <aside className="md:w-56 md:shrink-0">
        <div className="sticky top-6 space-y-6">
          <div>
            <p className="text-xs font-medium uppercase tracking-[0.2em] text-emerald-400/80">
              Analytics
            </p>
            <h1 className="mt-1 text-lg font-semibold text-white">
              Retail Insights
            </h1>
            <p className="mt-1 text-xs text-[var(--color-muted)]">
              Transaction intelligence
            </p>
          </div>
          <nav className="flex flex-row gap-1 overflow-x-auto pb-2 md:flex-col md:overflow-visible md:pb-0">
            {NAV.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                className={cn(
                  "whitespace-nowrap rounded-xl px-3 py-2 text-left text-sm transition-all duration-200",
                  section === item.id
                    ? "bg-white/10 text-white shadow-inner"
                    : "text-[var(--color-muted)] hover:bg-white/5 hover:text-white"
                )}
              >
                {item.label}
              </button>
            ))}
          </nav>
          <a
            href="/data/retail_sales_dataset.csv"
            download="retail_sales_dataset.csv"
            className="hidden md:block"
          >
            <Button variant="outline" className="w-full text-xs">
              Download dataset
            </Button>
          </a>
        </div>
      </aside>

      <main className="min-w-0 flex-1 space-y-8">
        {section === "overview" && raw && analysis && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Key figures from the loaded transaction history.">
              Overview
            </SectionTitle>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: "Transactions", value: raw.length.toLocaleString() },
                {
                  label: "Unique customers",
                  value: new Set(raw.map((r) => r.Customer_ID)).size.toLocaleString(),
                },
                {
                  label: "Categories",
                  value: new Set(raw.map((r) => r.Product_Category)).size,
                },
                {
                  label: "Date range",
                  value: (() => {
                    const ds = raw
                      .map((r) => new Date(r.Date).getTime())
                      .filter((t) => !Number.isNaN(t));
                    if (!ds.length) return "—";
                    const min = new Date(Math.min(...ds));
                    const max = new Date(Math.max(...ds));
                    return `${min.toISOString().slice(0, 7)} → ${max.toISOString().slice(0, 7)}`;
                  })(),
                },
              ].map((m) => (
                <Card key={m.label} className="p-5">
                  <p className="text-xs uppercase tracking-wider text-[var(--color-muted)]">
                    {m.label}
                  </p>
                  <p className="mt-2 text-2xl font-semibold tabular-nums text-white">
                    {m.value}
                  </p>
                </Card>
              ))}
            </div>
            <Card className="mt-6">
              <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <h3 className="font-medium text-white">Dataset preview</h3>
                <Input
                  placeholder="Filter rows…"
                  value={tableFilter}
                  onChange={(e) => setTableFilter(e.target.value)}
                  className="sm:max-w-xs"
                />
              </div>
              <div className="overflow-x-auto rounded-xl border border-white/5">
                <table className="w-full min-w-[640px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/10 text-[var(--color-muted)]">
                      {Object.keys(raw[0] ?? {}).map((k) => (
                        <th key={k} className="px-3 py-2 font-medium">
                          {k}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPreview.map((row, i) => (
                      <tr
                        key={i}
                        className="border-b border-white/5 hover:bg-white/[0.03]"
                      >
                        {Object.values(row).map((v, j) => (
                          <td key={j} className="px-3 py-2 tabular-nums text-white/90">
                            {String(v)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </section>
        )}

        {section === "statistics" && raw && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Distributions and relationships in the raw dataset.">
              Dataset statistics
            </SectionTitle>
            <Card className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-[var(--color-muted)]">
                    <th className="py-2 text-left">Column</th>
                    <th className="py-2">Count</th>
                    <th className="py-2">Mean</th>
                    <th className="py-2">Std</th>
                    <th className="py-2">Min</th>
                    <th className="py-2">Max</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.map((s) => (
                    <tr key={s.column} className="border-b border-white/5">
                      <td className="py-2 font-mono text-xs text-emerald-300/90">
                        {s.column}
                      </td>
                      <td className="py-2 text-center tabular-nums">{s.count}</td>
                      <td className="py-2 text-center tabular-nums">
                        {s.mean.toFixed(2)}
                      </td>
                      <td className="py-2 text-center tabular-nums">
                        {s.std.toFixed(2)}
                      </td>
                      <td className="py-2 text-center tabular-nums">
                        {s.min.toFixed(2)}
                      </td>
                      <td className="py-2 text-center tabular-nums">
                        {s.max.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Avg spend by category
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={catSpend} layout="vertical" margin={{ left: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis type="number" stroke="#94a3b8" />
                      <YAxis dataKey="name" type="category" width={88} stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="avg" fill="#34d399" radius={[0, 8, 8, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Transactions by gender
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={genderCounts}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="name" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="value" fill="#22d3ee" radius={[8, 8, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">Age distribution</h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={histogram(raw.map((r) => r.Age), 20).map((b) => ({
                        bin: `${b.lo}-${b.hi}`,
                        n: b.count,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="bin" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="n" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Total amount distribution
                </h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={histogram(raw.map((r) => r.Total_Amount), 30).map(
                        (b) => ({
                          bin: `${Math.round(b.lo)}-${Math.round(b.hi)}`,
                          n: b.count,
                        })
                      )}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="bin" tick={{ fontSize: 9 }} stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="n" fill="#fb7185" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
            <Card className="mt-6">
              <h3 className="mb-4 text-sm font-medium text-white">
                Numeric correlation (Pearson)
              </h3>
              <div className="overflow-x-auto">
                <table className="mx-auto text-sm">
                  <thead>
                    <tr>
                      <th />
                      {["Age", "Qty", "Price", "Total"].map((h) => (
                        <th key={h} className="px-2 py-1 text-[var(--color-muted)]">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {corr.map((row, i) => (
                      <tr key={i}>
                        <td className="pr-2 text-[var(--color-muted)]">
                          {["Age", "Qty", "Price", "Total"][i]}
                        </td>
                        {row.map((v, j) => (
                          <td
                            key={j}
                            className="px-2 py-1 text-center tabular-nums"
                            style={{
                              background: `color-mix(in oklch, oklch(0.55 0.14 165) ${Math.abs(v) * 80}%, transparent)`,
                            }}
                          >
                            {v.toFixed(2)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </section>
        )}

        {section === "clustering" && analysis && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="K-means on scaled age, quantity, and total amount.">
              Clustering (K-means)
            </SectionTitle>
            <div className="grid gap-4 sm:grid-cols-3">
              <Card>
                <p className="text-xs text-[var(--color-muted)]">Selected K</p>
                <p className="mt-1 text-3xl font-semibold text-white">
                  {analysis.clustering.k}
                </p>
              </Card>
            </div>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">Elbow (WCSS)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={analysis.clustering.ks.map((k, i) => ({
                        k,
                        wcss: analysis.clustering.wcss[i],
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="k" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Line
                        type="monotone"
                        dataKey="wcss"
                        stroke="#34d399"
                        strokeWidth={2}
                        dot
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  PCA projection (2D)
                </h3>
                <p className="mb-2 text-xs text-[var(--color-muted)]">
                  PC1 {(analysis.clustering.pcaExplained[0] * 100).toFixed(1)}% · PC2{" "}
                  {(analysis.clustering.pcaExplained[1] * 100).toFixed(1)}%
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 8, right: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="x" name="PC1" stroke="#94a3b8" />
                      <YAxis dataKey="y" name="PC2" stroke="#94a3b8" />
                      <Tooltip
                        cursor={{ strokeDasharray: "3 3" }}
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      {Array.from({ length: analysis.clustering.k }).map((_, c) => (
                        <Scatter
                          key={c}
                          name={clusterLabelsMap(analysis.clustering.k)[c]}
                          data={analysis.clustering.pcaPoints.filter(
                            (_, i) => analysis.clustering.labels[i] === c
                          )}
                          fill={CLUSTER_COLORS[c % CLUSTER_COLORS.length]}
                        />
                      ))}
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
            <Card className="mt-6">
              <h3 className="mb-4 text-sm font-medium text-white">
                Age vs total (scaled) by cluster
              </h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                    <XAxis dataKey="x" name="Age (scaled)" stroke="#94a3b8" />
                    <YAxis dataKey="y" name="Total (scaled)" stroke="#94a3b8" />
                    <Tooltip
                      contentStyle={{
                        background: "#0f172a",
                        border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: 12,
                      }}
                    />
                    {Array.from({ length: analysis.clustering.k }).map((_, c) => (
                      <Scatter
                        key={c}
                        data={analysis.clustering.ageVsTotal.filter(
                          (p) => p.cluster === c
                        )}
                        fill={CLUSTER_COLORS[c % CLUSTER_COLORS.length]}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-4 flex flex-wrap gap-3 text-xs">
                {Object.entries(
                  clusterLabelsMap(analysis.clustering.k)
                ).map(([k, name]) => (
                  <span key={k} className="flex items-center gap-1.5">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{
                        background:
                          CLUSTER_COLORS[Number(k) % CLUSTER_COLORS.length],
                      }}
                    />
                    <span className="text-[var(--color-muted)]">{name}</span>
                  </span>
                ))}
              </div>
            </Card>
            <Card className="mt-6 overflow-x-auto">
              <h3 className="mb-4 text-sm font-medium text-white">Cluster profiles</h3>
              <table className="w-full min-w-[480px] text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-[var(--color-muted)]">
                    <th className="py-2 text-left">Cluster</th>
                    <th className="py-2">Age</th>
                    <th className="py-2">Qty</th>
                    <th className="py-2">Price / unit</th>
                    <th className="py-2">Total</th>
                  </tr>
                </thead>
                <tbody>
                  {analysis.clustering.profile.map((p) => (
                    <tr key={p.name} className="border-b border-white/5">
                      <td className="py-2 font-mono text-xs text-emerald-300/90">
                        {p.name}
                      </td>
                      <td className="py-2 tabular-nums">{p.Age}</td>
                      <td className="py-2 tabular-nums">{p.Quantity}</td>
                      <td className="py-2 tabular-nums">{p.Price_per_Unit}</td>
                      <td className="py-2 tabular-nums">{p.Total_Amount}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <Card className="mt-6">
              <h3 className="mb-4 text-sm font-medium text-white">Cluster sizes</h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={analysis.clustering.sizes}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" />
                    <Tooltip
                      contentStyle={{
                        background: "#0f172a",
                        border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: 12,
                      }}
                    />
                    <Bar dataKey="count" fill="#34d399" radius={[8, 8, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </section>
        )}

        {section === "classification" && analysis && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Spending tier prediction (Low / Medium / High).">
              Classification
            </SectionTitle>
            <div className="grid gap-4 md:grid-cols-3">
              <Card>
                <p className="text-xs text-[var(--color-muted)]">Naive Bayes</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {(analysis.classification.nbAccuracy * 100).toFixed(2)}%
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--color-muted)]">Decision tree</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {(analysis.classification.dtAccuracy * 100).toFixed(2)}%
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--color-muted)]">Best model</p>
                <p className="mt-1 text-lg font-semibold text-emerald-300">
                  {analysis.classification.bestModel}
                </p>
              </Card>
            </div>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <CmCard title="Naive Bayes — confusion" cm={analysis.classification.nbCm} />
              <CmCard title="Decision tree — confusion" cm={analysis.classification.dtCm} />
            </div>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Accuracy comparison
                </h3>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={[
                        {
                          name: "Naive Bayes",
                          acc: analysis.classification.nbAccuracy * 100,
                        },
                        {
                          name: "Decision tree",
                          acc: analysis.classification.dtAccuracy * 100,
                        },
                      ]}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="name" stroke="#94a3b8" />
                      <YAxis domain={[0, 100]} stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="acc" fill="#22d3ee" radius={[8, 8, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Predict spending tier
                </h3>
                <div className="grid gap-3 sm:grid-cols-3">
                  <label className="text-xs text-[var(--color-muted)]">
                    Age
                    <Input
                      type="number"
                      min={18}
                      max={80}
                      value={clfForm.age}
                      onChange={(e) =>
                        setClfForm((f) => ({
                          ...f,
                          age: Number(e.target.value),
                        }))
                      }
                      className="mt-1"
                    />
                  </label>
                  <label className="text-xs text-[var(--color-muted)]">
                    Quantity
                    <Input
                      type="number"
                      min={1}
                      max={20}
                      value={clfForm.quantity}
                      onChange={(e) =>
                        setClfForm((f) => ({
                          ...f,
                          quantity: Number(e.target.value),
                        }))
                      }
                      className="mt-1"
                    />
                  </label>
                  <label className="text-xs text-[var(--color-muted)]">
                    Price / unit
                    <Input
                      type="number"
                      min={1}
                      step={0.01}
                      value={clfForm.price}
                      onChange={(e) =>
                        setClfForm((f) => ({
                          ...f,
                          price: Number(e.target.value),
                        }))
                      }
                      className="mt-1"
                    />
                  </label>
                </div>
                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  <label className="text-xs text-[var(--color-muted)]">
                    Gender
                    <Select
                      value={clfForm.gender}
                      onChange={(e) =>
                        setClfForm((f) => ({
                          ...f,
                          gender: e.target.value as "Male" | "Female",
                        }))
                      }
                      className="mt-1"
                    >
                      <option value="Female">Female</option>
                      <option value="Male">Male</option>
                    </Select>
                  </label>
                  <label className="text-xs text-[var(--color-muted)]">
                    Category
                    <Select
                      value={clfForm.category}
                      onChange={(e) =>
                        setClfForm((f) => ({
                          ...f,
                          category: e.target.value as typeof clfForm.category,
                        }))
                      }
                      className="mt-1"
                    >
                      <option value="Beauty">Beauty</option>
                      <option value="Clothing">Clothing</option>
                      <option value="Electronics">Electronics</option>
                    </Select>
                  </label>
                </div>
                <Button
                  className="mt-4 w-full"
                  onClick={() =>
                    setClfPred(
                      predictTier(
                        analysis.classification,
                        clfForm,
                        analysis.bounds
                      )
                    )
                  }
                >
                  Predict tier
                </Button>
                {clfPred && (
                  <div className="mt-4 space-y-3">
                    <p className="text-emerald-300">
                      Predicted tier:{" "}
                      <strong className="text-white">{clfPred.tier}</strong>
                    </p>
                    <div className="h-44">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={clfPred.proba}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                          <XAxis dataKey="tier" stroke="#94a3b8" />
                          <YAxis domain={[0, 1]} stroke="#94a3b8" />
                          <Bar dataKey="p" fill="#34d399" radius={[6, 6, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </Card>
            </div>
          </section>
        )}

        {section === "association" && analysis && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Date-based baskets and Apriori-style rules.">
              Association rules
            </SectionTitle>
            <div className="grid gap-4 md:grid-cols-2">
              <Card>
                <p className="text-xs text-[var(--color-muted)]">Day baskets</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {analysis.association.basketCount}
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--color-muted)]">
                  Multi-category days
                </p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {analysis.association.multiItemBaskets}
                </p>
              </Card>
            </div>
            {analysis.association.topRules.length === 0 ? (
              <Card className="mt-6 border-amber-500/20 bg-amber-500/5">
                <p className="text-sm text-amber-200/90">
                  No rules at the current support threshold. Try loading more
                  diverse data.
                </p>
              </Card>
            ) : (
              <>
                <Card className="mt-6 overflow-x-auto">
                  <h3 className="mb-4 text-sm font-medium text-white">
                    Top rules (by lift)
                  </h3>
                  <table className="w-full min-w-[640px] text-sm">
                    <thead>
                      <tr className="border-b border-white/10 text-[var(--color-muted)]">
                        <th className="py-2 text-left">Antecedent</th>
                        <th className="py-2 text-left">Consequent</th>
                        <th className="py-2">Support</th>
                        <th className="py-2">Confidence</th>
                        <th className="py-2">Lift</th>
                      </tr>
                    </thead>
                    <tbody>
                      {analysis.association.topRules.map((r, i) => (
                        <tr key={i} className="border-b border-white/5">
                          <td className="py-2 font-mono text-xs">{r.antecedents}</td>
                          <td className="py-2 font-mono text-xs">{r.consequents}</td>
                          <td className="py-2 tabular-nums">{r.support.toFixed(4)}</td>
                          <td className="py-2 tabular-nums">
                            {r.confidence.toFixed(4)}
                          </td>
                          <td className="py-2 tabular-nums">{r.lift.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Card>
                <div className="mt-6 grid gap-6 lg:grid-cols-2">
                  <Card>
                    <h3 className="mb-4 text-sm font-medium text-white">
                      Support vs confidence
                    </h3>
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart>
                          <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                          <XAxis
                            dataKey="support"
                            name="Support"
                            stroke="#94a3b8"
                          />
                          <YAxis
                            dataKey="confidence"
                            name="Confidence"
                            stroke="#94a3b8"
                          />
                          <Tooltip
                            cursor={{ strokeDasharray: "3 3" }}
                            contentStyle={{
                              background: "#0f172a",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: 12,
                            }}
                          />
                          <Scatter
                            data={analysis.association.rules}
                            fill="#34d399"
                          />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>
                  <Card>
                    <h3 className="mb-4 text-sm font-medium text-white">
                      Frequent itemsets (support)
                    </h3>
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={analysis.association.frequentItemsetSupport}
                          layout="vertical"
                          margin={{ left: 8 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                          <XAxis type="number" stroke="#94a3b8" />
                          <YAxis
                            dataKey="label"
                            type="category"
                            width={120}
                            tick={{ fontSize: 10 }}
                            stroke="#94a3b8"
                          />
                          <Tooltip
                            contentStyle={{
                              background: "#0f172a",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: 12,
                            }}
                          />
                          <Bar dataKey="support" fill="#22d3ee" radius={[0, 6, 6, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>
                </div>
              </>
            )}
          </section>
        )}

        {section === "regression" && analysis && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Linear model for total transaction amount.">
              Regression
            </SectionTitle>
            <div className="grid gap-4 sm:grid-cols-3">
              <Card>
                <p className="text-xs text-[var(--color-muted)]">R²</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {analysis.regression.r2.toFixed(4)}
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--color-muted)]">RMSE</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {analysis.regression.rmse.toFixed(2)}
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--color-muted)]">MAE</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {analysis.regression.mae.toFixed(2)}
                </p>
              </Card>
            </div>
            <Card className="mt-6">
              <h3 className="mb-2 text-sm font-medium text-white">Equation</h3>
              <pre className="overflow-x-auto whitespace-pre-wrap rounded-xl bg-black/40 p-4 font-mono text-xs text-emerald-200/90">
                {analysis.regression.equation}
              </pre>
            </Card>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">
                  Actual vs predicted (test)
                </h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis
                        type="number"
                        dataKey="x"
                        name="Actual"
                        stroke="#94a3b8"
                      />
                      <YAxis
                        type="number"
                        dataKey="y"
                        name="Pred"
                        stroke="#94a3b8"
                      />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <ReferenceLine
                        stroke="#f472b6"
                        strokeDasharray="4 4"
                        segment={(() => {
                          const xs = analysis.regression.yTest;
                          const ys = analysis.regression.yPredTest;
                          const a = [...xs, ...ys];
                          const lo = Math.min(...a);
                          const hi = Math.max(...a);
                          return [
                            { x: lo, y: lo },
                            { x: hi, y: hi },
                          ];
                        })()}
                      />
                      <Scatter
                        data={analysis.regression.yTest.map((a, i) => ({
                          x: a,
                          y: analysis.regression.yPredTest[i],
                        }))}
                        fill="#34d399"
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <h3 className="mb-4 text-sm font-medium text-white">Residuals</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={analysis.regression.residuals
                        .slice(0, 40)
                        .map((r, i) => ({ i, r }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                      <XAxis dataKey="i" hide />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          background: "#0f172a",
                          border: "1px solid rgba(255,255,255,0.1)",
                          borderRadius: 12,
                        }}
                      />
                      <Bar dataKey="r" fill="#a78bfa" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
            <Card className="mt-6">
              <h3 className="mb-4 text-sm font-medium text-white">
                |Coefficient| (importance)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={analysis.regression.coefficients}
                    layout="vertical"
                    margin={{ left: 16 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff18" />
                    <XAxis type="number" stroke="#94a3b8" />
                    <YAxis
                      dataKey="feature"
                      type="category"
                      width={120}
                      tick={{ fontSize: 11 }}
                      stroke="#94a3b8"
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#0f172a",
                        border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: 12,
                      }}
                    />
                    <Bar dataKey="abs" fill="#22d3ee" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card className="mt-6">
              <h3 className="mb-4 text-sm font-medium text-white">
                Predict total amount
              </h3>
              <div className="grid gap-3 sm:grid-cols-3">
                <label className="text-xs text-[var(--color-muted)]">
                  Age
                  <Input
                    type="number"
                    value={regForm.age}
                    onChange={(e) =>
                      setRegForm((f) => ({ ...f, age: Number(e.target.value) }))
                    }
                    className="mt-1"
                  />
                </label>
                <label className="text-xs text-[var(--color-muted)]">
                  Quantity
                  <Input
                    type="number"
                    value={regForm.quantity}
                    onChange={(e) =>
                      setRegForm((f) => ({
                        ...f,
                        quantity: Number(e.target.value),
                      }))
                    }
                    className="mt-1"
                  />
                </label>
                <label className="text-xs text-[var(--color-muted)]">
                  Price / unit
                  <Input
                    type="number"
                    value={regForm.price}
                    onChange={(e) =>
                      setRegForm((f) => ({
                        ...f,
                        price: Number(e.target.value),
                      }))
                    }
                    className="mt-1"
                  />
                </label>
              </div>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <label className="text-xs text-[var(--color-muted)]">
                  Gender
                  <Select
                    value={regForm.gender}
                    onChange={(e) =>
                      setRegForm((f) => ({
                        ...f,
                        gender: e.target.value as "Male" | "Female",
                      }))
                    }
                    className="mt-1"
                  >
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                  </Select>
                </label>
                <label className="text-xs text-[var(--color-muted)]">
                  Category
                  <Select
                    value={regForm.category}
                    onChange={(e) =>
                      setRegForm((f) => ({
                        ...f,
                        category: e.target.value as typeof regForm.category,
                      }))
                    }
                    className="mt-1"
                  >
                    <option value="Beauty">Beauty</option>
                    <option value="Clothing">Clothing</option>
                    <option value="Electronics">Electronics</option>
                  </Select>
                </label>
              </div>
              <Button
                className="mt-4"
                onClick={() =>
                  setRegPred(predictTotal(analysis.regression, regForm))
                }
              >
                Predict total
              </Button>
              {regPred !== null && (
                <p className="mt-4 text-lg text-emerald-300">
                  Predicted total:{" "}
                  <strong className="text-white">{regPred.toFixed(2)}</strong>
                </p>
              )}
            </Card>
          </section>
        )}

        {section === "data" && (
          <section className="animate-in fade-in duration-500">
            <SectionTitle subtitle="Download the canonical dataset or merge new CSV rows and re-run analysis in the browser.">
              Data
            </SectionTitle>
            <Card>
              <p className="text-sm text-[var(--color-muted)]">
                The bundled file lives at{" "}
                <code className="rounded bg-white/10 px-1.5 py-0.5 text-emerald-300">
                  /data/retail_sales_dataset.csv
                </code>
                . Use the button below for a direct download.
              </p>
              <a
                href="/data/retail_sales_dataset.csv"
                download="retail_sales_dataset.csv"
                className="mt-4 inline-block"
              >
                <Button>Download CSV</Button>
              </a>
            </Card>
            <Card className="mt-6">
              <h3 className="mb-2 text-sm font-medium text-white">
                Upload additional rows (CSV)
              </h3>
              <p className="text-xs text-[var(--color-muted)]">
                Required columns: Transaction ID, Date, Customer ID, Gender, Age,
                Product Category, Quantity, Price per Unit, Total Amount
              </p>
              <input
                type="file"
                accept=".csv"
                className="mt-4 block w-full text-sm text-[var(--color-muted)] file:mr-4 file:rounded-lg file:border-0 file:bg-emerald-600/80 file:px-4 file:py-2 file:text-sm file:text-white"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file || !raw) return;
                  const text = await file.text();
                  const parsed = Papa.parse<Record<string, string>>(text, {
                    header: true,
                    skipEmptyLines: true,
                  });
                  const first = parsed.data[0];
                  if (!first) return;
                  const canonicalFirst = Object.fromEntries(
                    Object.entries(first).map(([k, v]) => [
                      canonicalizeColumnName(k),
                      v,
                    ])
                  );
                  const miss = validateRawColumns(canonicalFirst);
                  if (miss.length) {
                    setError(`Missing columns: ${miss.join(", ")}`);
                    return;
                  }
                  const newRows = parseRawCsvStrings(parsed.data);
                  setRaw([...raw, ...newRows]);
                  setError(null);
                }}
              />
              {raw && (
                <p className="mt-4 text-sm text-emerald-300/90">
                  Loaded {raw.length.toLocaleString()} rows (merged in session).
                </p>
              )}
            </Card>
          </section>
        )}
      </main>
    </div>
  );
}

function histogram(values: number[], bins: number) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const w = (max - min) / bins || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) {
    let i = Math.floor((v - min) / w);
    if (i >= bins) i = bins - 1;
    if (i < 0) i = 0;
    counts[i]++;
  }
  return counts.map((count, i) => ({
    lo: min + i * w,
    hi: min + (i + 1) * w,
    count,
  }));
}

function CmCard({ title, cm }: { title: string; cm: number[][] }) {
  const max = Math.max(...cm.flat(), 1);
  return (
    <Card>
      <h3 className="mb-4 text-sm font-medium text-white">{title}</h3>
      <div className="overflow-x-auto">
        <table className="mx-auto text-sm">
          <thead>
            <tr>
              <th />
              {TARGET_NAMES.map((t) => (
                <th key={t} className="px-2 py-1 text-xs text-[var(--color-muted)]">
                  Pred {t}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.map((row, i) => (
              <tr key={i}>
                <td className="pr-2 text-xs text-[var(--color-muted)]">
                  Actual {TARGET_NAMES[i]}
                </td>
                {row.map((v, j) => (
                  <td
                    key={j}
                    className="px-2 py-2 text-center tabular-nums text-white"
                    style={{
                      background: `rgba(52, 211, 153, ${0.15 + (v / max) * 0.65})`,
                    }}
                  >
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
