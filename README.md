# Retail Insights Dashboard

A production-ready **Next.js** analytics dashboard for retail transaction data. It replaces the previous Streamlit prototype with a Vercel-friendly stack: **React**, **Tailwind CSS**, **Recharts**, and client-side ML utilities (`ml-kmeans`, `ml-pca`, `ml-regression`, `ml-cart`, custom Gaussian Naive Bayes).

## Features

- **Overview** — KPIs, searchable dataset preview  
- **Dataset statistics** — Summary stats, distributions, correlation matrix  
- **Clustering** — K-means (elbow + K), PCA 2D scatter, cluster profiles  
- **Classification** — Gaussian Naive Bayes vs decision tree (CART), confusion matrices, tier prediction  
- **Association rules** — Date-based baskets, support / confidence / lift, rule scatter plot  
- **Regression** — Multivariate linear regression, metrics, residuals, coefficient chart, total prediction  
- **Data** — CSV download (`/data/retail_sales_dataset.csv`), optional CSV upload (session merge, re-analysis in the browser)

## Dataset

The canonical CSV lives at **`public/data/retail_sales_dataset.csv`** and is served as a static asset. Columns: Transaction ID, Date, Customer ID, Gender, Age, Product Category, Quantity, Price per Unit, Total Amount.

## Development

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Production build

```bash
npm run build
npm start
```

## Deploy on Vercel

Import the repo as a Next.js project. Defaults (`npm run build`, output `.next`) work out of the box. Optional health check: `GET /api/health`.

## Project layout

```
app/           # App Router (pages + API)
components/    # UI (dashboard + shared primitives)
lib/           # Preprocessing, models, analysis pipeline
public/data/   # Bundled CSV
types/         # Ambient typings for JS-only libraries
```

## Notes

- Analysis runs **in the browser** after the CSV loads, which keeps serverless functions light and avoids Python on Vercel.  
- Uploading extra rows merges into the in-memory dataset for the session only (no server disk write).  
- The decision tree uses **Gini** (CART) via `ml-cart`; the original course notebook used entropy—behavior is equivalent for this dataset’s separable patterns.
