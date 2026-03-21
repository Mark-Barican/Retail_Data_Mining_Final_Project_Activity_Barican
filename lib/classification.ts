import { Matrix } from "ml-matrix";
import { DecisionTreeClassifier } from "ml-cart";
import { GaussianNB } from "./gaussianNb";
import type { ProcessedRow } from "./types";
import { CLF_FEATURE_KEYS, TARGET_NAMES } from "./types";

function mulberry32(seed: number) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

export function stratifiedTrainTestSplit(
  X: number[][],
  y: number[],
  testSize: number,
  seed: number
): { XTrain: number[][]; XTest: number[][]; yTrain: number[]; yTest: number[] } {
  const rng = mulberry32(seed);
  const byClass = new Map<number, number[]>();
  for (let i = 0; i < y.length; i++) {
    const lab = y[i];
    if (!byClass.has(lab)) byClass.set(lab, []);
    byClass.get(lab)!.push(i);
  }
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  for (const indices of byClass.values()) {
    const shuffled = [...indices];
    shuffleInPlace(shuffled, rng);
    const len = shuffled.length;
    const nTest =
      len <= 1
        ? 0
        : Math.max(1, Math.min(len - 1, Math.round(len * testSize)));
    testIdx.push(...shuffled.slice(0, nTest));
    trainIdx.push(...shuffled.slice(nTest));
  }
  const pick = (idx: number[]) => idx.sort((a, b) => a - b);
  const tr = pick(trainIdx);
  const te = pick(testIdx);
  return {
    XTrain: tr.map((i) => X[i]),
    XTest: te.map((i) => X[i]),
    yTrain: tr.map((i) => y[i]),
    yTest: te.map((i) => y[i]),
  };
}

export function confusionMatrix(
  yTrue: number[],
  yPred: number[],
  nClass: number
): number[][] {
  const cm = Array.from({ length: nClass }, () => Array(nClass).fill(0));
  for (let i = 0; i < yTrue.length; i++) {
    cm[yTrue[i]][yPred[i]]++;
  }
  return cm;
}

export function accuracy(yTrue: number[], yPred: number[]): number {
  let c = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === yPred[i]) c++;
  }
  return c / yTrue.length;
}

export function extractClfMatrix(df: ProcessedRow[]): {
  X: number[][];
  y: number[];
} {
  const X = df.map((row) =>
    CLF_FEATURE_KEYS.map((k) => row[k as keyof ProcessedRow] as number)
  );
  const y = df.map((row) => row.Spending_Tier_Enc);
  return { X, y };
}

export interface ClassificationResult {
  nbAccuracy: number;
  dtAccuracy: number;
  bestModel: "Naive Bayes" | "Decision Tree";
  nbCm: number[][];
  dtCm: number[][];
  nbModel: GaussianNB;
  dtModel: DecisionTreeClassifier;
  featureCols: typeof CLF_FEATURE_KEYS;
}

export function runClassification(df: ProcessedRow[]): ClassificationResult {
  const { X, y } = extractClfMatrix(df);
  const { XTrain, XTest, yTrain, yTest } = stratifiedTrainTestSplit(
    X,
    y,
    0.25,
    42
  );

  const nb = new GaussianNB();
  nb.fit(XTrain, yTrain);
  const nbPred = nb.predict(XTest);

  const dt = new DecisionTreeClassifier({
    gainFunction: "gini",
    maxDepth: 6,
    minNumSamples: 2,
  });
  dt.train(new Matrix(XTrain), yTrain);
  const dtPred = dt.predict(new Matrix(XTest));

  const nbAcc = accuracy(yTest, nbPred);
  const dtAcc = accuracy(yTest, dtPred);

  const bestModel: ClassificationResult["bestModel"] =
    nbAcc >= dtAcc ? "Naive Bayes" : "Decision Tree";

  return {
    nbAccuracy: nbAcc,
    dtAccuracy: dtAcc,
    bestModel,
    nbCm: confusionMatrix(yTest, nbPred, TARGET_NAMES.length),
    dtCm: confusionMatrix(yTest, dtPred, TARGET_NAMES.length),
    nbModel: nb,
    dtModel: dt,
    featureCols: CLF_FEATURE_KEYS,
  };
}

export function predictTier(
  clf: ClassificationResult,
  input: {
    age: number;
    quantity: number;
    price: number;
    gender: "Male" | "Female";
    category: "Beauty" | "Clothing" | "Electronics";
  },
  bounds: {
    age: { min: number; max: number };
    qty: { min: number; max: number };
    price: { min: number; max: number };
  },
  month = 6,
  dow = 2
): { tier: string; proba: { tier: string; p: number }[] } {
  const gEnc = input.gender === "Male" ? 1 : 0;
  const cb = input.category === "Beauty" ? 1 : 0;
  const cc = input.category === "Clothing" ? 1 : 0;
  const ce = input.category === "Electronics" ? 1 : 0;
  const ageSc =
    (input.age - bounds.age.min) / (bounds.age.max - bounds.age.min || 1);
  const qtySc =
    (input.quantity - bounds.qty.min) / (bounds.qty.max - bounds.qty.min || 1);
  const priceSc =
    (input.price - bounds.price.min) / (bounds.price.max - bounds.price.min || 1);

  const row = [
    ageSc,
    qtySc,
    priceSc,
    gEnc,
    cb,
    cc,
    ce,
    month,
    dow,
  ];

  let tierIdx: number;
  let proba: number[];

  if (clf.bestModel === "Naive Bayes") {
    proba = clf.nbModel.predictProba([row])[0];
    tierIdx = proba.indexOf(Math.max(...proba));
  } else {
    tierIdx = clf.dtModel.predict(new Matrix([row]))[0] as number;
    proba = [0, 0, 0];
    proba[tierIdx] = 1;
  }

  return {
    tier: TARGET_NAMES[tierIdx as 0 | 1 | 2],
    proba: TARGET_NAMES.map((t, i) => ({ tier: t, p: proba[i] })),
  };
}
