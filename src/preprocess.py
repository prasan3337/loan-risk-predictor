import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
import joblib

def main():
    # Setup paths
    workspace_dir = "d:/Projects for ml"
    artifacts_dir = os.path.join(workspace_dir, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    csv_path = os.path.join(workspace_dir, "Loan Prediction.csv")
    print(f"Reading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # 1. Basic Cleaning
    # Drop "Id" since it's just an index and has no predictive power
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
        
    print(f"Dataset shape after cleaning: {df.shape}")
    
    # Extract categories for Streamlit dropdown menus
    categories = {
        "Married/Single": sorted(df["Married/Single"].dropna().unique().tolist()),
        "House_Ownership": sorted(df["House_Ownership"].dropna().unique().tolist()),
        "Car_Ownership": sorted(df["Car_Ownership"].dropna().unique().tolist()),
        "Profession": sorted(df["Profession"].dropna().unique().tolist()),
        "CITY": sorted(df["CITY"].dropna().unique().tolist()),
        "STATE": sorted(df["STATE"].dropna().unique().tolist())
    }
    
    categories_path = os.path.join(artifacts_dir, "categories.json")
    with open(categories_path, "w") as f:
        json.dump(categories, f, indent=4)
    print(f"Saved categories JSON for Streamlit UI to {categories_path}")
    
    # 2. Separate Features and Target
    target_col = "Risk_Flag"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset!")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 3. Stratified Split (80% Train, 20% Test)
    print("Splitting data into 80/20 train/test sets (stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    
    # Combine and save train/test CSVs to artifacts for consistent use across files
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_path = os.path.join(artifacts_dir, "train.csv")
    test_path = os.path.join(artifacts_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved train split ({len(train_df)} rows) to {train_path}")
    print(f"Saved test split ({len(test_df)} rows) to {test_path}")
    
    # 4. Define Column Transformer
    num_cols = ["Income", "Age", "Experience", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS"]
    low_card_cat_cols = ["Married/Single", "Car_Ownership", "House_Ownership"]
    high_card_cat_cols = ["Profession", "CITY", "STATE"]
    
    print("\nBuilding preprocessing pipeline...")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("low_card", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), low_card_cat_cols),
            ("high_card", TargetEncoder(random_state=42), high_card_cat_cols)
        ],
        remainder="drop"
    )
    
    # Fit the preprocessor on training data
    print("Fitting preprocessor pipeline on training features...")
    preprocessor.fit(X_train, y_train)
    
    # Save the preprocessor
    preprocessor_path = os.path.join(artifacts_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Successfully saved preprocessing pipeline to {preprocessor_path}")

if __name__ == "__main__":
    main()
