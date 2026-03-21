import { cn } from "@/lib/cn";

export function Card({
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-2xl border border-white/[0.08] bg-[oklch(0.17_0.025_260_/_0.85)] p-6 shadow-xl shadow-black/20 backdrop-blur-md transition-all duration-300 hover:border-white/[0.12]",
        className
      )}
      {...props}
    >
      {children}
    </div>
  );
}

export function Button({
  className,
  variant = "primary",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "ghost" | "outline";
}) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex items-center justify-center rounded-xl px-4 py-2.5 text-sm font-medium transition-all duration-200 active:scale-[0.98] disabled:pointer-events-none disabled:opacity-50",
        variant === "primary" &&
          "bg-[oklch(0.55_0.14_165)] text-white shadow-lg shadow-emerald-950/40 hover:bg-[oklch(0.5_0.14_165)]",
        variant === "ghost" &&
          "bg-white/5 text-[var(--color-ink)] hover:bg-white/10",
        variant === "outline" &&
          "border border-white/15 bg-transparent hover:bg-white/5",
        className
      )}
      {...props}
    />
  );
}

export function Input({
  className,
  ...props
}: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-[var(--color-ink)] outline-none ring-emerald-500/30 transition focus:border-emerald-500/40 focus:ring-2",
        className
      )}
      {...props}
    />
  );
}

export function Select({
  className,
  ...props
}: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        "w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-[var(--color-ink)] outline-none ring-emerald-500/30 transition focus:border-emerald-500/40 focus:ring-2",
        className
      )}
      {...props}
    />
  );
}

export function SectionTitle({
  children,
  subtitle,
}: {
  children: React.ReactNode;
  subtitle?: string;
}) {
  return (
    <div className="mb-6">
      <h2 className="text-xl font-semibold tracking-tight text-white md:text-2xl">
        {children}
      </h2>
      {subtitle ? (
        <p className="mt-1 max-w-2xl text-sm text-[var(--color-muted)]">
          {subtitle}
        </p>
      ) : null}
    </div>
  );
}
