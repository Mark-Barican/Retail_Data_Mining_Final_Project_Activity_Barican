import type { ProcessedRow, RawRetailRow } from "./types";

export const EXPECTED_CANONICAL_COLUMNS = [
  "Transaction_ID",
  "Date",
  "Customer_ID",
  "Gender",
  "Age",
  "Product_Category",
  "Quantity",
  "Price_per_Unit",
  "Total_Amount",
] as const;

export function canonicalizeColumnName(name: string): string {
  return name.trim().replace(/\s+/g, "_");
}

export function parseRawCsvRows(rows: Record<string, string | number>[]): RawRetailRow[] {
  return rows.map((r) => {
    const o: Record<string, string | number> = {};
    for (const [k, v] of Object.entries(r)) {
      o[canonicalizeColumnName(k)] = v;
    }
    return {
      Transaction_ID: o.Transaction_ID ?? "",
      Date: String(o.Date ?? ""),
      Customer_ID: String(o.Customer_ID ?? ""),
      Gender: String(o.Gender ?? ""),
      Age: Number(o.Age),
      Product_Category: String(o.Product_Category ?? ""),
      Quantity: Number(o.Quantity),
      Price_per_Unit: Number(o.Price_per_Unit),
      Total_Amount: Number(o.Total_Amount),
    };
  });
}

/** Normalize Papa-parse rows (string values) into typed retail rows. */
export function parseRawCsvStrings(rows: Record<string, string>[]): RawRetailRow[] {
  return rows.map((r) => {
    const o: Record<string, string> = {};
    for (const [k, v] of Object.entries(r)) {
      o[canonicalizeColumnName(k)] = String(v ?? "").trim();
    }
    return {
      Transaction_ID: o.Transaction_ID,
      Date: o.Date,
      Customer_ID: o.Customer_ID,
      Gender: o.Gender,
      Age: Number(o.Age),
      Product_Category: o.Product_Category,
      Quantity: Number(o.Quantity),
      Price_per_Unit: Number(o.Price_per_Unit),
      Total_Amount: Number(o.Total_Amount),
    };
  });
}

function parseDate(d: string): Date {
  const x = new Date(d);
  if (Number.isNaN(x.getTime())) throw new Error(`Invalid date: ${d}`);
  return x;
}

function ageGroupEnc(age: number): number {
  if (age < 20) return 0;
  if (age < 35) return 1;
  if (age < 55) return 2;
  return 3;
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] === undefined) return sorted[base];
  return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
}

function minMax(
  values: number[],
  cols: { min: number; max: number }[]
): number[] {
  return values.map((v, i) => {
    const { min, max } = cols[i];
    if (max === min) return 0;
    return (v - min) / (max - min);
  });
}

type RowWithTime = RawRetailRow & { Month: number; DayOfWeek: number };

/**
 * Full preprocessing pipeline matching the original Python implementation.
 */
export function runPipeline(raw: RawRetailRow[]): ProcessedRow[] {
  let rows: RowWithTime[] = raw.map((r) => {
    const d = parseDate(r.Date);
    return {
      ...r,
      Month: d.getMonth() + 1,
      DayOfWeek: d.getDay() === 0 ? 6 : d.getDay() - 1,
    };
  });

  const seen = new Set<string>();
  rows = rows.filter((r) => {
    const key = JSON.stringify(r);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });

  const amounts = rows.map((r) => r.Total_Amount);
  const sortedAmt = [...amounts].sort((a, b) => a - b);
  const lowThresh = quantile(sortedAmt, 0.33);
  const highThresh = quantile(sortedAmt, 0.67);

  const spendingTier = (amt: number): "Low" | "Medium" | "High" => {
    if (amt <= lowThresh) return "Low";
    if (amt <= highThresh) return "Medium";
    return "High";
  };

  const tierEnc: Record<string, number> = { Low: 0, Medium: 1, High: 2 };

  const genderEnc = (g: string) => (g === "Male" ? 1 : 0);

  const catOneHot = (cat: string) => ({
    Cat_Beauty: cat === "Beauty" ? 1 : 0,
    Cat_Clothing: cat === "Clothing" ? 1 : 0,
    Cat_Electronics: cat === "Electronics" ? 1 : 0,
  });

  const ageNums = rows.map((r) => r.Age);
  const qtyNums = rows.map((r) => r.Quantity);
  const priceNums = rows.map((r) => r.Price_per_Unit);
  const totalNums = rows.map((r) => r.Total_Amount);

  const mins = [
    Math.min(...ageNums),
    Math.min(...qtyNums),
    Math.min(...priceNums),
    Math.min(...totalNums),
  ];
  const maxs = [
    Math.max(...ageNums),
    Math.max(...qtyNums),
    Math.max(...priceNums),
    Math.max(...totalNums),
  ];
  const scaleBounds = mins.map((min, i) => ({ min, max: maxs[i] }));

  return rows.map((r) => {
    const cats = catOneHot(r.Product_Category);
    const [ageS, qtyS, priceS, totalS] = minMax(
      [r.Age, r.Quantity, r.Price_per_Unit, r.Total_Amount],
      scaleBounds
    );
    const st = spendingTier(r.Total_Amount);
    return {
      Age: r.Age,
      Quantity: r.Quantity,
      Price_per_Unit: r.Price_per_Unit,
      Total_Amount: r.Total_Amount,
      Month: r.Month,
      DayOfWeek: r.DayOfWeek,
      Gender_Enc: genderEnc(r.Gender),
      ...cats,
      Age_Scaled: ageS,
      Quantity_Scaled: qtyS,
      Price_per_Unit_Scaled: priceS,
      Total_Amount_Scaled: totalS,
      Spending_Tier_Enc: tierEnc[st],
      Spending_Tier: st,
      Age_Group_Enc: ageGroupEnc(r.Age),
    };
  });
}

export function validateRawColumns(row: Record<string, unknown>): string[] {
  const keys = new Set(Object.keys(row).map(canonicalizeColumnName));
  return EXPECTED_CANONICAL_COLUMNS.filter((c) => !keys.has(c)).map(String);
}
