import { kmeans } from "ml-kmeans";
import { PCA } from "ml-pca";
import { Matrix } from "ml-matrix";
import type { ProcessedRow } from "./types";
import { CLUSTER_FEATURE_KEYS } from "./types";

export function clusterLabelsMap(k: number): Record<number, string> {
  if (k === 3) {
    return {
      0: "Cluster_0_Budget_Buyers",
      1: "Cluster_1_Mid_Tier_Customers",
      2: "Cluster_2_High_Value_Customers",
    };
  }
  if (k === 4) {
    return {
      0: "Cluster_0_Budget_Buyers",
      1: "Cluster_1_Young_Occasional",
      2: "Cluster_2_Mid_Tier_Customers",
      3: "Cluster_3_High_Value_Customers",
    };
  }
  return Object.fromEntries(
    Array.from({ length: k }, (_, i) => [i, `Cluster_${i}`])
  );
}

function inertia(
  data: number[][],
  clusters: number[],
  centroids: number[][],
  distance: (a: number[], b: number[]) => number
): number {
  let s = 0;
  for (let i = 0; i < data.length; i++) {
    s += distance(data[i], centroids[clusters[i]]);
  }
  return s;
}

export function elbowOptimalK(
  X: number[][],
  kMin = 1,
  kMax = 10
): { optimalK: number; wcss: number[]; ks: number[] } {
  const ks: number[] = [];
  const wcss: number[] = [];
  for (let k = kMin; k <= kMax; k++) {
    const result = kmeans(X, k, {
      initialization: "kmeans++",
      maxIterations: 500,
      seed: 42,
    });
    wcss.push(
      inertia(X, result.clusters, result.centroids, result.distance)
    );
    ks.push(k);
  }

  if (wcss.length < 3) {
    return { optimalK: 3, wcss, ks };
  }

  const deltas = wcss.slice(0, -1).map((w, i) => wcss[i + 1] - wcss[i]);
  const secondDiff = deltas.slice(0, -1).map((d, i) => deltas[i + 1] - d);
  let idx = 0;
  let best = -Infinity;
  for (let i = 0; i < secondDiff.length; i++) {
    const v = Math.abs(secondDiff[i]);
    if (v > best) {
      best = v;
      idx = i;
    }
  }
  let optimalK = ks[idx + 2];
  if (optimalK < 2 || optimalK > 6) optimalK = 3;
  return { optimalK, wcss, ks };
}

export function runKMeans(X: number[][], k: number) {
  return kmeans(X, k, {
    initialization: "kmeans++",
    maxIterations: 500,
    seed: 42,
  });
}

export function pcaProject2D(X: number[][]) {
  const pca = new PCA(new Matrix(X), { scale: false, center: true });
  const projected = pca.predict(new Matrix(X), { nComponents: 2 });
  const ev = pca.getExplainedVariance();
  const rows = projected.to2DArray();
  return {
    points: rows.map((r) => ({ x: r[0], y: r[1] })),
    explained: [ev[0] ?? 0, ev[1] ?? 0],
  };
}

export function extractClusterMatrix(df: ProcessedRow[]): number[][] {
  return df.map((row) =>
    CLUSTER_FEATURE_KEYS.map((k) => row[k as keyof ProcessedRow] as number)
  );
}

export function clusterProfileTable(
  df: ProcessedRow[],
  labels: number[],
  k: number
): { name: string; Age: number; Quantity: number; Price_per_Unit: number; Total_Amount: number }[] {
  const names = clusterLabelsMap(k);
  const groups = new Map<number, ProcessedRow[]>();
  for (let i = 0; i < df.length; i++) {
    const lab = labels[i];
    if (!groups.has(lab)) groups.set(lab, []);
    groups.get(lab)!.push(df[i]);
  }
  return [...groups.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([c, rows]) => {
      const n = rows.length;
      const mean = (fn: (r: ProcessedRow) => number) =>
        rows.reduce((s, r) => s + fn(r), 0) / n;
      return {
        name: names[c] ?? `Cluster_${c}`,
        Age: Math.round(mean((r) => r.Age) * 100) / 100,
        Quantity: Math.round(mean((r) => r.Quantity) * 100) / 100,
        Price_per_Unit: Math.round(mean((r) => r.Price_per_Unit) * 100) / 100,
        Total_Amount: Math.round(mean((r) => r.Total_Amount) * 100) / 100,
      };
    });
}

export function clusterSizes(labels: number[], k: number): { name: string; count: number }[] {
  const names = clusterLabelsMap(k);
  const counts = new Array(k).fill(0);
  for (const l of labels) {
    if (l >= 0 && l < k) counts[l]++;
  }
  return counts.map((count, i) => ({ name: names[i] ?? `Cluster_${i}`, count }));
}
