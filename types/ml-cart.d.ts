declare module "ml-cart" {
  import type { Matrix } from "ml-matrix";

  export class DecisionTreeClassifier {
    constructor(
      options?: {
        gainFunction?: "gini" | string;
        maxDepth?: number;
        minNumSamples?: number;
      },
      model?: unknown
    );
    train(trainingSet: Matrix | number[][], trainingLabels: number[]): void;
    predict(toPredict: Matrix | number[][]): number[];
  }
}
