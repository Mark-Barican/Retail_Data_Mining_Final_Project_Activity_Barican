# Retail Data Mining - Multi-Algorithm Customer Behavior Analysis

This is my final project for the Data Mining course. The goal was to take a real retail
sales dataset and apply multiple data mining techniques to extract useful business insights.
I ended up covering clustering, classification, association rule mining, and regression,
plus built a Streamlit dashboard on top of everything so the results are actually viewable
without having to read through terminal output.

---

## The Business Problem

A retail company wants to better understand its customers - who are the high-value shoppers,
what products tend to be bought together, and can the model predict how much a customer is likely
to spend? These are pretty common questions in retail analytics, and this project walks
through a complete pipeline to answer them using data mining.

---

## Dataset

The dataset has 1,000 transaction records covering sales across three product categories:
Beauty, Clothing, and Electronics. Each row represents a single purchase and includes:

| Column | Description |
|---|---|
| Transaction ID | Unique transaction identifier |
| Date | Purchase date (2023) |
| Customer ID | Unique customer identifier |
| Gender | Male / Female |
| Age | Customer age (18-64) |
| Product Category | Beauty, Clothing, or Electronics |
| Quantity | Items purchased (1-4) |
| Price per Unit | Unit price in currency |
| Total Amount | Total transaction value |

---

## Methodology

### 1. Data Preprocessing (`src/preprocessing.py`)

The first step was cleaning and preparing the data before feeding it into any model.

- Loaded the CSV with pandas and inspected for nulls and duplicates (found 1 duplicate, removed it)
- Parsed the Date column and extracted Month and DayOfWeek as new features
- Dropped identifier columns (Transaction ID, Customer ID) since they are not predictive features
- Discretized Age into four life-stage groups: Teen, Young Adult, Adult, Senior
- Created a Spending Tier target variable (Low / Medium / High) from Total Amount quantiles
- Applied one-hot encoding to Product Category (3 columns) and binary encoding to Gender
- Applied Min-Max scaling to numerical features for clustering (Euclidean distance is sensitive to scale)

### 2. Clustering Analysis (`src/clustering.py`)

K-Means was used to segment customers into groups based on Age, Quantity, and Total Amount.

The Elbow Method was used to pick K. I plotted WCSS against K values from 1-10 and found
the elbow at K=3. The three clusters came out as:

| Cluster | Avg Age | Avg Total Amount | Profile |
|---|---|---|---|
| Budget Buyers | 42.0 | 253.74 | Small baskets, price-sensitive shoppers |
| Mid-Tier Customers | 41.8 | 126.55 | Frequent buyers of lower-priced items |
| High-Value Customers | 39.5 | 1365.58 | Premium purchasers, high spend per transaction |

The PCA projection shows reasonable separation between High-Value and the other two clusters,
which makes sense given the large spend gap.

### 3. Classification Analysis (`src/classification.py`)

The classification task was to predict a customer's Spending Tier (Low / Medium / High)
from their demographic and transaction features.

I compared two algorithms:

- **Gaussian Naive Bayes** - a probabilistic classifier that assumes feature independence
- **Decision Tree with entropy criterion** - mirrors the C4.5 algorithm used in the course

Split: 75% training, 25% testing (stratified to keep class ratios consistent).

| Model | Test Accuracy | Notes |
|---|---|---|
| Naive Bayes | 80.40% | Decent on Low and High tiers, struggles with Medium |
| Decision Tree (Entropy) | 100.00% | Perfect on both test set and 5-fold CV |

The Decision Tree hits perfect accuracy because Total Amount is mathematically determined
by Quantity and Price per Unit, and the Spending Tier was derived from Total Amount. The
tree learned this arithmetic pattern directly. I've noted this as a limitation and
discussed it in the validation section.

### 4. Association Rule Mining (`src/association_rules.py`)

Applied the Apriori algorithm to find co-purchase patterns.

Since each customer only made a single transaction in this dataset, I used a date-based
basket approach: all product categories purchased on the same calendar date were grouped
into a basket. This produced 345 baskets, 240 of which had more than one category.

The rules extracted show that all three categories (Beauty, Clothing, Electronics) co-occur
on roughly 35-38% of days, with confidence values around 55-63%. Lift values are near 1.0,
which indicates the categories are approximately equally popular and do not have strong
directional co-purchase dependency. This is actually expected given only 3 categories exist.
The high confidence values still justify cross-category promotions.

### 5. Regression Analysis (`src/regression.py`)

Linear Regression was used to predict Total Amount from Age, Quantity, Price per Unit,
Gender, and Product Category.

```
Total_Amount = -409.92 + (-0.84 * Age) + (176.89 * Quantity) + (2.48 * Price_per_Unit)
               + (19.68 * Gender_Enc) + (-1.41 * Cat_Beauty) + (-3.30 * Cat_Clothing)
               + (4.71 * Cat_Electronics)
```

- R-squared: **0.8626** - the model explains 86.26% of variance in Total Amount
- RMSE: 208.37
- MAE: 173.43

Quantity has by far the highest coefficient, which makes sense - buying more units is the
biggest lever on total spend. The relatively high R-squared is partly explained by the
mathematical relationship between quantity, price, and total (Total = Price x Quantity).

### 6. Model Validation (`src/model_validation.py`)

All models were evaluated as follows:
- Clustering: Elbow Method (WCSS) for K selection
- Classification: Stratified 75/25 split + 5-fold cross-validation
- Regression: Held-out test set with R2, RMSE, and MAE + residual plot inspection
- Association Rules: Lift threshold and confidence filtering to ensure rules are non-trivial

---

## Business Insights and Recommendations

**From Clustering:**
- The High-Value segment (~1/3 of customers) drives a disproportionate share of revenue.
  Prioritize loyalty programs and premium offers for this group.
- Budget Buyers are the price-sensitive majority. Flash sales, limited-time discounts,
  and value bundles are the most effective tactics here.

**From Classification:**
- Spending Tier can be predicted reliably from just a few transaction features.
  This enables proactive segmentation: assign a predicted tier the moment a customer
  adds items to their cart, and trigger the appropriate promotion in real time.

**From Association Rules:**
- All three categories show roughly 55-65% co-occurrence on any shopping day.
  Consider multi-category promotions (e.g., "10% off when you shop Beauty and Electronics
  together") to capitalize on this natural cross-category traffic.

**From Regression:**
- Quantity is the strongest predictor of transaction value. Strategies that increase
  basket size - volume discounts, BOGO offers, bundle deals - have the highest
  potential to lift per-transaction revenue.
- Electronics commands a higher average price per unit. Prioritizing Electronics
  placement and promotion should raise the average transaction value.

---

## Project Structure

```
project/
  data/
    retail_sales_dataset.csv
  src/
    preprocessing.py       - data loading, cleaning, encoding, normalization
    clustering.py          - K-Means with Elbow Method
    classification.py      - Naive Bayes + Decision Tree
    association_rules.py   - Apriori rule mining
    regression.py          - Linear Regression
    model_validation.py    - validation summary and learning curves
  dashboard/
    app.py                 - Streamlit real-time dashboard
  models/                  - saved model .pkl files (generated on run)
  outputs/                 - all plots and charts (generated on run)
  run_analysis.py          - master script to run everything
  requirements.txt
  README.md
```

---

## How to Run

### Requirements

Python 3.10+ is required.

```bash
pip install -r requirements.txt
```

### Run the Full Analysis

From the project root directory:

```bash
python run_analysis.py
```

This runs all five analyses in sequence and saves all plots to `outputs/`
and trained models to `models/`.

### Launch the Dashboard

```bash
streamlit run streamlit_app.py
```

The dashboard will open at `http://localhost:8501`. It includes live predictions,
interactive input forms, and all visualizations from the analysis.

For Streamlit Community Cloud deployment, set the app file to:

`streamlit_app.py`

---

## Dependencies

- pandas, numpy - data handling
- scikit-learn - K-Means, Naive Bayes, Decision Tree, Linear Regression, metrics
- mlxtend - Apriori algorithm and association rule extraction
- matplotlib, seaborn - visualizations
- streamlit - interactive dashboard
- joblib - model persistence

See `requirements.txt` for pinned versions.

---

## Known Limitations

- Only 3 product categories exist in the dataset, which limits the depth and
  interpretability of association rule mining.
- The 100% Decision Tree accuracy is a consequence of the target variable being
  mathematically derivable from features in the dataset. In a real-world problem
  with noisier data, this would not happen.
- Each customer has exactly one transaction, so customer lifetime value analysis
  and repeat purchase modeling are not possible with this dataset.
- No demographic segmentation beyond age and gender is available.
