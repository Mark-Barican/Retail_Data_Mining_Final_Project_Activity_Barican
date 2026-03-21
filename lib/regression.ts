import { MultivariateLinearRegression } from "ml-regression";
import type { ProcessedRow } from "./types";
import { REG_FEATURE_KEYS } from "./types";

function stratifiedShuffleSplit(
  X: number[][],
  y: number[],
  testSize: number,
  seed: number
): { XTrain: number[][]; XTest: number[][]; yTrain: number[]; yTest: number[] } {
  const rng = (function mulberry32(s: number) {
    return function () {
      let t = (s += 0x6d2b79f5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  })(seed);
  const idx = X.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const nTest = Math.max(1, Math.round(idx.length * testSize));
  const testIdx = idx.slice(0, nTest);
  const trainIdx = idx.slice(nTest);
  return {
    XTrain: trainIdx.map((i) => X[i]),
    XTest: testIdx.map((i) => X[i]),
    yTrain: trainIdx.map((i) => y[i]),
    yTest: testIdx.map((i) => y[i]),
  };
}

function r2Score(yTrue: number[], yPred: number[]): number {
  const mean = yTrue.reduce((a, b) => a + b, 0) / yTrue.length;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ssRes += (yTrue[i] - yPred[i]) ** 2;
    ssTot += (yTrue[i] - mean) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

function rmse(yTrue: number[], yPred: number[]): number {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) {
    s += (yTrue[i] - yPred[i]) ** 2;
  }
  return Math.sqrt(s / yTrue.length);
}

function mae(yTrue: number[], yPred: number[]): number {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) {
    s += Math.abs(yTrue[i] - yPred[i]);
  }
  return s / yTrue.length;
}

export function extractRegMatrix(df: ProcessedRow[]) {
  const X = df.map((row) =>
    REG_FEATURE_KEYS.map((k) => row[k as keyof ProcessedRow] as number)
  );
  const y = df.map((r) => r.Total_Amount);
  return { X, y };
}

export interface RegressionResult {
  intercept: number;
  coefficients: { feature: string; value: number; abs: number }[];
  equation: string;
  r2: number;
  rmse: number;
  mae: number;
  yTest: number[];
  yPredTest: number[];
  residuals: number[];
  model: MultivariateLinearRegression;
}

export function runRegression(df: ProcessedRow[]): RegressionResult {
  const { X, y } = extractRegMatrix(df);
  const { XTrain, XTest, yTrain, yTest } = stratifiedShuffleSplit(
    X,
    y,
    0.25,
    42
  );

  const yTrainM = yTrain.map((v) => [v]);
  const mlr = new MultivariateLinearRegression(XTrain, yTrainM);

  const yPredTestRaw = mlr.predict(XTest) as number[][];
  const yPredTest = yPredTestRaw.map((v) =>
    Array.isArray(v) ? (v[0] as number) : (v as number)
  );

  const wM = mlr.weights;
  const interceptVal = mlr.intercept ? wM[wM.length - 1][0] : 0;
  const coefs = mlr.intercept
    ? wM.slice(0, -1).map((row) => row[0])
    : wM.map((row) => row[0]);

  const terms = REG_FEATURE_KEYS.map((f, i) => ({
    feature: f,
    value: coefs[i] ?? 0,
    abs: Math.abs(coefs[i] ?? 0),
  })).sort((a, b) => b.abs - a.abs);

  const eq =
    `Total_Amount = ${interceptVal.toFixed(4)} + ` +
    REG_FEATURE_KEYS.map(
      (f, i) => `(${coefs[i]?.toFixed(4) ?? "0"} * ${f})`
    ).join(" + ");

  const residuals = yTest.map((yt, i) => yt - yPredTest[i]);

  return {
    intercept: interceptVal,
    coefficients: terms,
    equation: eq,
    r2: r2Score(yTest, yPredTest),
    rmse: rmse(yTest, yPredTest),
    mae: mae(yTest, yPredTest),
    yTest,
    yPredTest,
    residuals,
    model: mlr,
  };
}

export function predictTotal(
  reg: RegressionResult,
  input: {
    age: number;
    quantity: number;
    price: number;
    gender: "Male" | "Female";
    category: "Beauty" | "Clothing" | "Electronics";
  }
): number {
  const gEnc = input.gender === "Male" ? 1 : 0;
  const cb = input.category === "Beauty" ? 1 : 0;
  const cc = input.category === "Clothing" ? 1 : 0;
  const ce = input.category === "Electronics" ? 1 : 0;
  const row = [
    input.age,
    input.quantity,
    input.price,
    gEnc,
    cb,
    cc,
    ce,
  ];
  const p = reg.model.predict(row) as number[] | number[][] | unknown;
  if (Array.isArray(p)) {
    const first = p[0];
    if (typeof first === "number") return first;
    if (Array.isArray(first)) return first[0] as number;
  }
  return Number(p);
}
