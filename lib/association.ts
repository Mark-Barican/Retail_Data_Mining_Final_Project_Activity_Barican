import type { RawRetailRow } from "./types";

function parseDayKey(dateStr: string): string {
  const d = new Date(dateStr);
  if (Number.isNaN(d.getTime())) return dateStr;
  return d.toISOString().slice(0, 10);
}

/** Same strategy as Python: baskets = distinct categories per calendar day. */
export function buildDateBaskets(raw: RawRetailRow[]): string[][] {
  const byDate = new Map<string, Set<string>>();
  for (const r of raw) {
    const day = parseDayKey(r.Date);
    if (!byDate.has(day)) byDate.set(day, new Set());
    byDate.get(day)!.add(r.Product_Category);
  }
  return [...byDate.values()].map((s) => [...s].sort());
}

function keySet(items: string[]): string {
  return [...items].sort().join("|");
}

function allNonEmptySubsets(items: string[]): string[][] {
  const out: string[][] = [];
  const n = items.length;
  for (let mask = 1; mask < 1 << n; mask++) {
    const sub: string[] = [];
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) sub.push(items[i]);
    }
    out.push(sub);
  }
  return out;
}

function subsets<T>(arr: T[]): T[][] {
  const out: T[][] = [];
  const n = arr.length;
  for (let mask = 1; mask < (1 << n) - 1; mask++) {
    const sub: T[] = [];
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) sub.push(arr[i]);
    }
    out.push(sub);
  }
  return out;
}

function countContains(transaction: string[], itemset: string[]): boolean {
  return itemset.every((it) => transaction.includes(it));
}

function supportOf(
  itemset: string[],
  transactions: string[][],
  n: number
): number {
  let c = 0;
  for (const t of transactions) {
    if (countContains(t, itemset)) c++;
  }
  return c / n;
}

/** Frequent itemsets via exhaustive enumeration (small category universe). */
function frequentItemsets(
  transactions: string[][],
  items: string[],
  minSupport: number
): Map<string, string[]> {
  const n = transactions.length;
  const frequent = new Map<string, string[]>();
  for (const is of allNonEmptySubsets(items)) {
    const s = supportOf(is, transactions, n);
    if (s >= minSupport) {
      frequent.set(keySet(is), [...is].sort());
    }
  }
  return frequent;
}

export interface AssociationRuleRow {
  antecedents: string;
  consequents: string;
  support: number;
  confidence: number;
  lift: number;
}

export interface AssociationResult {
  rules: AssociationRuleRow[];
  topRules: AssociationRuleRow[];
  frequentItemsetSupport: { label: string; support: number }[];
  basketCount: number;
  multiItemBaskets: number;
}

export function runAssociationMining(
  raw: RawRetailRow[],
  minSupport = 0.05,
  minConfidence = 0.1
): AssociationResult {
  const baskets = buildDateBaskets(raw);
  const n = baskets.length;
  const multiItem = baskets.filter((b) => b.length > 1).length;

  const itemSet = new Set<string>();
  for (const b of baskets) {
    for (const x of b) itemSet.add(x);
  }
  const items = [...itemSet].sort();

  if (items.length === 0) {
    return {
      rules: [],
      topRules: [],
      frequentItemsetSupport: [],
      basketCount: n,
      multiItemBaskets: multiItem,
    };
  }

  const freqMap = frequentItemsets(baskets, items, minSupport);
  const freqList = [...freqMap.values()];

  const supportCache = new Map<string, number>();
  function sup(is: string[]): number {
    const k = keySet(is);
    if (!supportCache.has(k)) {
      supportCache.set(k, supportOf(is, baskets, n));
    }
    return supportCache.get(k)!;
  }

  const rules: AssociationRuleRow[] = [];

  for (const itemset of freqList) {
    if (itemset.length < 2) continue;
    const sAB = sup(itemset);
    for (const ant of subsets(itemset)) {
      if (ant.length === 0 || ant.length === itemset.length) continue;
      const cons = itemset.filter((x) => !ant.includes(x));
      if (cons.length === 0) continue;
      const sA = sup(ant);
      if (sA === 0) continue;
      const confidence = sAB / sA;
      if (confidence < minConfidence) continue;
      const sB = sup(cons);
      const lift = sB === 0 ? 0 : confidence / sB;
      rules.push({
        antecedents: [...ant].sort().join(", "),
        consequents: [...cons].sort().join(", "),
        support: sAB,
        confidence,
        lift,
      });
    }
  }

  rules.sort((a, b) => b.lift - a.lift);

  const topRules = rules.slice(0, 5);

  const fiSupport = [...freqMap.values()]
    .map((is) => ({
      label: [...is].sort().join(", "),
      support: sup(is),
    }))
    .sort((a, b) => a.support - b.support)
    .slice(-10);

  return {
    rules,
    topRules,
    frequentItemsetSupport: fiSupport,
    basketCount: n,
    multiItemBaskets: multiItem,
  };
}
