import type { ProcessedRow, RawRetailRow } from "./types";
import { runPipeline } from "./preprocessing";
import {
  elbowOptimalK,
  extractClusterMatrix,
  runKMeans,
  pcaProject2D,
  clusterProfileTable,
  clusterSizes,
} from "./clustering";
import { runClassification } from "./classification";
import { runRegression } from "./regression";
import { runAssociationMining } from "./association";

export interface FullAnalysis {
  raw: RawRetailRow[];
  processed: ProcessedRow[];
  clustering: {
    k: number;
    labels: number[];
    wcss: number[];
    ks: number[];
    pcaPoints: { x: number; y: number }[];
    pcaExplained: [number, number];
    ageVsTotal: { x: number; y: number; cluster: number }[];
    profile: ReturnType<typeof clusterProfileTable>;
    sizes: ReturnType<typeof clusterSizes>;
  };
  classification: ReturnType<typeof runClassification>;
  regression: ReturnType<typeof runRegression>;
  association: ReturnType<typeof runAssociationMining>;
  bounds: {
    age: { min: number; max: number };
    qty: { min: number; max: number };
    price: { min: number; max: number };
  };
}

export function runFullAnalysis(
  raw: RawRetailRow[]
): FullAnalysis {
  const processed = runPipeline(raw);
  const Xc = extractClusterMatrix(processed);
  const { optimalK, wcss, ks } = elbowOptimalK(Xc, 1, 10);
  const km = runKMeans(Xc, optimalK);
  const labels = km.clusters;
  const pca = pcaProject2D(Xc);
  const ageVsTotal = processed.map((row, i) => ({
    x: row.Age_Scaled,
    y: row.Total_Amount_Scaled,
    cluster: labels[i],
  }));

  const classification = runClassification(processed);
  const regression = runRegression(processed);
  const association = runAssociationMining(raw, 0.05, 0.1);

  const ages = processed.map((r) => r.Age);
  const qtys = processed.map((r) => r.Quantity);
  const prices = processed.map((r) => r.Price_per_Unit);

  return {
    raw,
    processed,
    clustering: {
      k: optimalK,
      labels,
      wcss,
      ks,
      pcaPoints: pca.points,
      pcaExplained: [pca.explained[0], pca.explained[1]] as [number, number],
      ageVsTotal,
      profile: clusterProfileTable(processed, labels, optimalK),
      sizes: clusterSizes(labels, optimalK),
    },
    classification,
    regression,
    association,
    bounds: {
      age: { min: Math.min(...ages), max: Math.max(...ages) },
      qty: { min: Math.min(...qtys), max: Math.max(...qtys) },
      price: { min: Math.min(...prices), max: Math.max(...prices) },
    },
  };
}
