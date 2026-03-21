import type { RawRetailRow } from "./types";

const NUM_COLS = ["Age", "Quantity", "Price_per_Unit", "Total_Amount"] as const;

export function summaryStats(rows: RawRetailRow[]) {
  return NUM_COLS.map((col) => {
    const vals = rows.map((r) => r[col as keyof RawRetailRow] as number);
    const n = vals.length;
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const sorted = [...vals].sort((a, b) => a - b);
    const std = Math.sqrt(
      vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1)
    );
    return {
      column: col,
      count: n,
      mean,
      std,
      min: sorted[0],
      max: sorted[n - 1],
    };
  });
}

function pearson(a: number[], b: number[]): number {
  const n = a.length;
  if (n === 0) return 0;
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const den = Math.sqrt(da * db);
  return den === 0 ? 0 : num / den;
}

export function correlationMatrix(rows: RawRetailRow[]): number[][] {
  const cols = NUM_COLS.map((c) =>
    rows.map((r) => r[c as keyof RawRetailRow] as number)
  );
  const k = cols.length;
  const m: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) {
      m[i][j] = pearson(cols[i], cols[j]);
    }
  }
  return m;
}
