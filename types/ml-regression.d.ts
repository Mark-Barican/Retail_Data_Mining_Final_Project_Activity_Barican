declare module "ml-regression" {
  export class MultivariateLinearRegression {
    weights: number[][];
    intercept: boolean;
    inputs: number;
    outputs: number;
    constructor(
      x: number[][] | boolean,
      y?: number[][] | Record<string, unknown>,
      options?: { intercept?: boolean; statistics?: boolean }
    );
    predict(
      x: number[] | number[][] | import("ml-matrix").Matrix
    ): number[] | number[][] | import("ml-matrix").Matrix;
  }
}
