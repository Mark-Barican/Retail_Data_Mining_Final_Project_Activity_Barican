"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { cn } from "@/lib/cn";
import { Input } from "@/components/ui";

type ClfForm = {
  age: number;
  quantity: number;
  price: number;
  gender: "Male" | "Female";
  category: "Beauty" | "Clothing" | "Electronics";
};

type RegForm = ClfForm;

const CATEGORIES: {
  id: ClfForm["category"];
  label: string;
  hint: string;
}[] = [
  { id: "Beauty", label: "Beauty", hint: "Cosmetics & care" },
  { id: "Clothing", label: "Clothing", hint: "Apparel & fashion" },
  { id: "Electronics", label: "Electronics", hint: "Tech & gadgets" },
];

function PanelShell({
  accent,
  icon,
  title,
  description,
  children,
}: {
  accent: "emerald" | "cyan";
  icon: React.ReactNode;
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  const ring =
    accent === "emerald"
      ? "from-emerald-500/25 via-emerald-400/5 to-transparent"
      : "from-cyan-500/25 via-sky-400/5 to-transparent";
  const glow =
    accent === "emerald"
      ? "shadow-[0_0_60px_-12px_rgba(52,211,153,0.35)]"
      : "shadow-[0_0_60px_-12px_rgba(34,211,238,0.3)]";

  return (
    <div
      className={cn(
        "relative overflow-hidden rounded-2xl border border-white/[0.09] bg-[oklch(0.14_0.03_260)]",
        glow
      )}
    >
      <div
        className={cn(
          "pointer-events-none absolute inset-0 bg-gradient-to-br opacity-90",
          ring
        )}
      />
      <div className="relative border-b border-white/[0.06] bg-black/20 px-5 py-5 sm:px-6">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex gap-4">
            <div
              className={cn(
                "flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl border border-white/10 bg-gradient-to-br shadow-inner",
                accent === "emerald"
                  ? "from-emerald-500/20 to-emerald-600/5 text-emerald-300"
                  : "from-cyan-500/20 to-cyan-600/5 text-cyan-300"
              )}
            >
              {icon}
            </div>
            <div>
              <h3 className="text-lg font-semibold tracking-tight text-white">
                {title}
              </h3>
              <p className="mt-1 max-w-md text-sm leading-relaxed text-[var(--color-muted)]">
                {description}
              </p>
            </div>
          </div>
        </div>
      </div>
      <div className="relative space-y-8 p-5 sm:p-6">{children}</div>
    </div>
  );
}

function FieldSection({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <span className="h-px flex-1 bg-gradient-to-r from-white/20 to-transparent" />
        <span className="text-[11px] font-semibold uppercase tracking-[0.2em] text-white/45">
          {label}
        </span>
        <span className="h-px flex-1 bg-gradient-to-l from-white/20 to-transparent" />
      </div>
      {children}
    </div>
  );
}

function SliderField({
  label,
  hint,
  value,
  onChange,
  min,
  max,
  step,
  format,
  accent,
}: {
  label: string;
  hint?: string;
  value: number;
  onChange: (n: number) => void;
  min: number;
  max: number;
  step: number;
  format: (n: number) => string;
  accent: "emerald" | "cyan";
}) {
  const accentClass =
    accent === "emerald"
      ? "accent-emerald-500 focus:ring-emerald-500/40"
      : "accent-cyan-500 focus:ring-cyan-500/40";

  return (
    <div className="rounded-xl border border-white/[0.06] bg-black/25 p-4 transition hover:border-white/[0.1]">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium text-white">{label}</p>
          {hint ? (
            <p className="mt-0.5 text-xs text-[var(--color-muted)]">{hint}</p>
          ) : null}
        </div>
        <div
          className={cn(
            "shrink-0 rounded-lg border px-2.5 py-1 font-mono text-sm tabular-nums text-white",
            accent === "emerald"
              ? "border-emerald-500/25 bg-emerald-500/10"
              : "border-cyan-500/25 bg-cyan-500/10"
          )}
        >
          {format(value)}
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className={cn(
          "mt-4 h-2 w-full cursor-pointer appearance-none rounded-full bg-white/[0.08] [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-white/20 [&::-webkit-slider-thumb]:shadow-md",
          accent === "emerald"
            ? "[&::-webkit-slider-thumb]:bg-emerald-400"
            : "[&::-webkit-slider-thumb]:bg-cyan-400",
          accentClass
        )}
      />
      <div className="mt-2 flex items-center justify-between text-[10px] text-white/35">
        <span>{format(min)}</span>
        <span>{format(max)}</span>
      </div>
    </div>
  );
}

function GenderChips({
  value,
  onChange,
  accent,
}: {
  value: "Male" | "Female";
  onChange: (v: "Male" | "Female") => void;
  accent: "emerald" | "cyan";
}) {
  const active =
    accent === "emerald"
      ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-100 shadow-[0_0_20px_-8px_rgba(52,211,153,0.5)]"
      : "border-cyan-400/50 bg-cyan-500/15 text-cyan-100 shadow-[0_0_20px_-8px_rgba(34,211,238,0.45)]";
  const idle =
    "border-white/[0.08] bg-white/[0.03] text-[var(--color-muted)] hover:border-white/15 hover:bg-white/[0.06]";

  return (
    <div className="grid grid-cols-2 gap-3">
      {(["Female", "Male"] as const).map((g) => (
        <button
          key={g}
          type="button"
          onClick={() => onChange(g)}
          className={cn(
            "flex flex-col items-center gap-1 rounded-xl border px-4 py-3 text-center transition-all duration-200",
            value === g ? active : idle
          )}
        >
          <span className="text-sm font-semibold">{g}</span>
          <span className="text-[10px] uppercase tracking-wider opacity-70">
            {g === "Female" ? "Segment A" : "Segment B"}
          </span>
        </button>
      ))}
    </div>
  );
}

function CategoryTiles({
  value,
  onChange,
  accent,
}: {
  value: ClfForm["category"];
  onChange: (v: ClfForm["category"]) => void;
  accent: "emerald" | "cyan";
}) {
  const active =
    accent === "emerald"
      ? "border-emerald-400/45 bg-emerald-500/[0.12] ring-1 ring-emerald-400/20"
      : "border-cyan-400/45 bg-cyan-500/[0.12] ring-1 ring-cyan-400/20";

  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {CATEGORIES.map((c) => (
        <button
          key={c.id}
          type="button"
          onClick={() => onChange(c.id)}
          className={cn(
            "group flex flex-col rounded-xl border border-white/[0.07] bg-black/20 p-4 text-left transition-all duration-200 hover:border-white/15",
            value === c.id ? active : "hover:bg-white/[0.04]"
          )}
        >
          <span className="text-sm font-semibold text-white">{c.label}</span>
          <span className="mt-1 text-xs text-[var(--color-muted)]">{c.hint}</span>
          <span
            className={cn(
              "mt-3 inline-flex h-1 w-8 rounded-full transition",
              value === c.id
                ? accent === "emerald"
                  ? "bg-emerald-400"
                  : "bg-cyan-400"
                : "bg-white/10 group-hover:bg-white/20"
            )}
          />
        </button>
      ))}
    </div>
  );
}

export function ClassificationPredictPanel({
  form,
  setForm,
  prediction,
}: {
  form: ClfForm;
  setForm: React.Dispatch<React.SetStateAction<ClfForm>>;
  prediction: { tier: string; proba: { tier: string; p: number }[] } | null;
}) {
  return (
    <PanelShell
      accent="emerald"
      title="Spending tier simulator"
      description="Adjust a synthetic basket — the tier and probabilities update live as you move sliders or change options."
      icon={
        <svg className="h-7 w-7" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={1.5}
            d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"
          />
        </svg>
      }
    >
      <FieldSection label="Shopper">
        <GenderChips
          value={form.gender}
          onChange={(gender) => setForm((f) => ({ ...f, gender }))}
          accent="emerald"
        />
      </FieldSection>

      <FieldSection label="Basket">
        <div className="grid gap-4 lg:grid-cols-3">
          <SliderField
            label="Age"
            hint="Customer age (years)"
            min={18}
            max={80}
            step={1}
            value={form.age}
            onChange={(age) => setForm((f) => ({ ...f, age }))}
            format={(n) => `${Math.round(n)} yrs`}
            accent="emerald"
          />
          <SliderField
            label="Quantity"
            hint="Units in cart"
            min={1}
            max={20}
            step={1}
            value={form.quantity}
            onChange={(quantity) => setForm((f) => ({ ...f, quantity }))}
            format={(n) => `${Math.round(n)}×`}
            accent="emerald"
          />
          <SliderField
            label="Unit price"
            hint="Price per unit (same currency as dataset)"
            min={1}
            max={5000}
            step={1}
            value={form.price}
            onChange={(price) => setForm((f) => ({ ...f, price }))}
            format={(n) =>
              n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n)}`
            }
            accent="emerald"
          />
        </div>
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="sm:col-span-3">
            <p className="mb-2 text-xs text-[var(--color-muted)]">
              Fine-tune numerics
            </p>
            <div className="grid grid-cols-3 gap-2">
              <Input
                type="number"
                min={18}
                max={80}
                value={form.age}
                onChange={(e) =>
                  setForm((f) => ({
                    ...f,
                    age: Math.min(80, Math.max(18, Number(e.target.value) || 18)),
                  }))
                }
                className="text-center font-mono text-xs"
              />
              <Input
                type="number"
                min={1}
                max={20}
                value={form.quantity}
                onChange={(e) =>
                  setForm((f) => ({
                    ...f,
                    quantity: Math.min(
                      20,
                      Math.max(1, Number(e.target.value) || 1)
                    ),
                  }))
                }
                className="text-center font-mono text-xs"
              />
              <Input
                type="number"
                min={1}
                step={0.01}
                value={form.price}
                onChange={(e) =>
                  setForm((f) => ({
                    ...f,
                    price: Math.max(1, Number(e.target.value) || 1),
                  }))
                }
                className="text-center font-mono text-xs"
              />
            </div>
          </div>
        </div>
      </FieldSection>

      <FieldSection label="Category">
        <CategoryTiles
          value={form.category}
          onChange={(category) => setForm((f) => ({ ...f, category }))}
          accent="emerald"
        />
      </FieldSection>

      {prediction ? (
        <div className="overflow-hidden rounded-xl border border-emerald-500/20 bg-gradient-to-br from-emerald-500/10 via-transparent to-transparent">
          <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-emerald-200/70">
                Predicted tier
              </p>
              <p className="mt-1 text-3xl font-bold tracking-tight text-white">
                {prediction.tier}
              </p>
              <p className="mt-1 text-xs text-[var(--color-muted)]">
                Class probability distribution from the selected model
              </p>
            </div>
            <div
              className={cn(
                "flex h-16 w-16 items-center justify-center rounded-2xl border border-white/10 text-2xl font-black text-white",
                prediction.tier === "High" && "bg-amber-500/20 text-amber-200",
                prediction.tier === "Medium" && "bg-sky-500/20 text-sky-200",
                prediction.tier === "Low" && "bg-slate-500/20 text-slate-200"
              )}
            >
              {prediction.tier === "High"
                ? "H"
                : prediction.tier === "Medium"
                  ? "M"
                  : "L"}
            </div>
          </div>
          <div className="h-48 border-t border-white/[0.06] bg-black/20 px-2 pb-2 pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={prediction.proba}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" vertical={false} />
                <XAxis dataKey="tier" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: "#0f172a",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: 12,
                  }}
                  formatter={(v: number) => [`${(v * 100).toFixed(1)}%`, "P"]}
                />
                <Bar dataKey="p" fill="#34d399" radius={[6, 6, 0, 0]} maxBarSize={48} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : null}
    </PanelShell>
  );
}

export function RegressionPredictPanel({
  form,
  setForm,
  predicted,
}: {
  form: RegForm;
  setForm: React.Dispatch<React.SetStateAction<RegForm>>;
  predicted: number | null;
}) {
  return (
    <PanelShell
      accent="cyan"
      title="Transaction total estimator"
      description="Uses the fitted linear model on raw-scale features. The estimate refreshes automatically when inputs change."
      icon={
        <svg className="h-7 w-7" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={1.5}
            d="M12 8c-1.657 0-3 .895-3 2s1.343 2 3 2 3 .895 3 2-1.343 2-3 2m0-8c1.11 0 2.08.402 2.599 1M12 8V7m0 1v8m0 0v1m0-1c-1.11 0-2.08-.402-2.599-1M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
          />
        </svg>
      }
    >
      <FieldSection label="Shopper">
        <GenderChips
          value={form.gender}
          onChange={(gender) => setForm((f) => ({ ...f, gender }))}
          accent="cyan"
        />
      </FieldSection>

      <FieldSection label="Line items">
        <div className="grid gap-4 lg:grid-cols-3">
          <SliderField
            label="Age"
            hint="Buyer age"
            min={18}
            max={80}
            step={1}
            value={form.age}
            onChange={(age) => setForm((f) => ({ ...f, age }))}
            format={(n) => `${Math.round(n)} yrs`}
            accent="cyan"
          />
          <SliderField
            label="Quantity"
            hint="How many units"
            min={1}
            max={20}
            step={1}
            value={form.quantity}
            onChange={(quantity) => setForm((f) => ({ ...f, quantity }))}
            format={(n) => `${Math.round(n)}×`}
            accent="cyan"
          />
          <SliderField
            label="Unit price"
            hint="Before tax / discounts"
            min={1}
            max={5000}
            step={1}
            value={form.price}
            onChange={(price) => setForm((f) => ({ ...f, price }))}
            format={(n) =>
              n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n)}`
            }
            accent="cyan"
          />
        </div>
        <div className="grid grid-cols-3 gap-2">
          <Input
            type="number"
            min={18}
            max={80}
            value={form.age}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                age: Math.min(80, Math.max(18, Number(e.target.value) || 18)),
              }))
            }
            className="text-center font-mono text-xs"
          />
          <Input
            type="number"
            min={1}
            max={20}
            value={form.quantity}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                quantity: Math.min(20, Math.max(1, Number(e.target.value) || 1)),
              }))
            }
            className="text-center font-mono text-xs"
          />
          <Input
            type="number"
            min={1}
            step={0.01}
            value={form.price}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                price: Math.max(1, Number(e.target.value) || 1),
              }))
            }
            className="text-center font-mono text-xs"
          />
        </div>
      </FieldSection>

      <FieldSection label="Category">
        <CategoryTiles
          value={form.category}
          onChange={(category) => setForm((f) => ({ ...f, category }))}
          accent="cyan"
        />
      </FieldSection>

      {predicted !== null ? (
        <div className="relative overflow-hidden rounded-xl border border-cyan-500/25 bg-gradient-to-br from-cyan-500/[0.12] via-transparent to-sky-500/[0.06] p-6">
          <div className="pointer-events-none absolute -right-8 -top-8 h-32 w-32 rounded-full bg-cyan-400/10 blur-2xl" />
          <p className="text-xs font-medium uppercase tracking-wider text-cyan-200/80">
            Estimated transaction total
          </p>
          <p className="mt-2 font-mono text-4xl font-bold tabular-nums tracking-tight text-white">
            {predicted.toLocaleString(undefined, {
              minimumFractionDigits: 2,
              maximumFractionDigits: 2,
            })}
          </p>
          <p className="mt-2 text-xs text-[var(--color-muted)]">
            Same units as <code className="rounded bg-white/10 px-1">Total Amount</code>{" "}
            in your dataset
          </p>
        </div>
      ) : null}
    </PanelShell>
  );
}
