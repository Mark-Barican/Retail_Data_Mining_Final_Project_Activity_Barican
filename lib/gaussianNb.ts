/**
 * Gaussian Naive Bayes (sklearn-compatible: normal per class/feature, var_smoothing).
 */
const VAR_SMOOTHING = 1e-9;

export class GaussianNB {
  private classLabels: number[] = [];
  private classCount = 0;
  private theta: number[][] = [];
  private sigma: number[][] = [];
  private classPrior: number[] = [];

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    if (n === 0) throw new Error("Empty training set");
    const nF = X[0].length;
    const byClass = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const c = y[i];
      if (!byClass.has(c)) byClass.set(c, []);
      byClass.get(c)!.push(i);
    }
    this.classLabels = [...byClass.keys()].sort((a, b) => a - b);
    this.classCount = this.classLabels.length;

    const epsilon = VAR_SMOOTHING * Math.max(...X.flat().map(Math.abs).concat([1e-12]));

    this.theta = [];
    this.sigma = [];
    this.classPrior = [];

    for (const c of this.classLabels) {
      const idx = byClass.get(c)!;
      const prior = idx.length / n;
      this.classPrior.push(prior);

      const mean = new Array(nF).fill(0);
      for (const i of idx) {
        for (let j = 0; j < nF; j++) mean[j] += X[i][j];
      }
      for (let j = 0; j < nF; j++) mean[j] /= idx.length;

      const varRow = new Array(nF).fill(0);
      for (const i of idx) {
        for (let j = 0; j < nF; j++) {
          const d = X[i][j] - mean[j];
          varRow[j] += d * d;
        }
      }
      for (let j = 0; j < nF; j++) {
        varRow[j] /= idx.length;
        varRow[j] += epsilon;
      }

      this.theta.push(mean);
      this.sigma.push(varRow);
    }
  }

  predictProba(X: number[][]): number[][] {
    return X.map((row) => this._probaRow(row));
  }

  predict(X: number[][]): number[] {
    return this.predictProba(X).map((p) => {
      let best = 0;
      for (let i = 1; i < p.length; i++) {
        if (p[i] > p[best]) best = i;
      }
      return this.classLabels[best];
    });
  }

  private _logNormal(x: number, mu: number, v: number): number {
    return -0.5 * Math.log(2 * Math.PI * v) - ((x - mu) ** 2) / (2 * v);
  }

  private _probaRow(row: number[]): number[] {
    const logP: number[] = [];
    for (let ci = 0; ci < this.classCount; ci++) {
      let lp = Math.log(this.classPrior[ci] + 1e-300);
      for (let j = 0; j < row.length; j++) {
        lp += this._logNormal(row[j], this.theta[ci][j], this.sigma[ci][j]);
      }
      logP.push(lp);
    }
    const maxLog = Math.max(...logP);
    const exp = logP.map((l) => Math.exp(l - maxLog));
    const s = exp.reduce((a, b) => a + b, 0);
    return exp.map((e) => e / s);
  }
}
