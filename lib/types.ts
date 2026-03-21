/** Raw CSV row after canonical column names */
export interface RawRetailRow {
  Transaction_ID: string | number;
  Date: string;
  Customer_ID: string;
  Gender: string;
  Age: number;
  Product_Category: string;
  Quantity: number;
  Price_per_Unit: number;
  Total_Amount: number;
}

/** Preprocessed row used by models */
export interface ProcessedRow {
  Age: number;
  Quantity: number;
  Price_per_Unit: number;
  Total_Amount: number;
  Month: number;
  DayOfWeek: number;
  Gender_Enc: number;
  Cat_Beauty: number;
  Cat_Clothing: number;
  Cat_Electronics: number;
  Age_Scaled: number;
  Quantity_Scaled: number;
  Price_per_Unit_Scaled: number;
  Total_Amount_Scaled: number;
  Spending_Tier_Enc: number;
  Spending_Tier: string;
  Age_Group_Enc: number;
}

export const CLF_FEATURE_KEYS = [
  "Age_Scaled",
  "Quantity_Scaled",
  "Price_per_Unit_Scaled",
  "Gender_Enc",
  "Cat_Beauty",
  "Cat_Clothing",
  "Cat_Electronics",
  "Month",
  "DayOfWeek",
] as const;

export const REG_FEATURE_KEYS = [
  "Age",
  "Quantity",
  "Price_per_Unit",
  "Gender_Enc",
  "Cat_Beauty",
  "Cat_Clothing",
  "Cat_Electronics",
] as const;

export const CLUSTER_FEATURE_KEYS = [
  "Age_Scaled",
  "Quantity_Scaled",
  "Total_Amount_Scaled",
] as const;

export const TARGET_NAMES = ["Low", "Medium", "High"] as const;

export type SectionId =
  | "overview"
  | "statistics"
  | "clustering"
  | "classification"
  | "association"
  | "regression"
  | "data";
