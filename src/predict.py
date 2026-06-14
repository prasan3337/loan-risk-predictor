import os
import argparse
import pandas as pd
import numpy as np
import joblib

def make_prediction(input_data, model_type="rf"):
    workspace_dir = "d:/Projects for ml"
    artifacts_dir = os.path.join(workspace_dir, "artifacts")
    
    # 1. Load preprocessor
    preprocessor_path = os.path.join(artifacts_dir, "preprocessor.joblib")
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor file not found at {preprocessor_path}. Run preprocess.py first.")
    preprocessor = joblib.load(preprocessor_path)
    
    # 2. Load specified model
    if model_type.lower() == "rf":
        model_file = "randomforest_model.joblib"
    elif model_type.lower() == "lr":
        model_file = "logisticregression_model.joblib"
    else:
        raise ValueError("Invalid model type! Choose 'rf' (Random Forest) or 'lr' (Logistic Regression).")
        
    model_path = os.path.join(artifacts_dir, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run train.py first.")
    model = joblib.load(model_path)
    
    # 3. Create DataFrame from input dictionary
    df = pd.DataFrame([input_data])
    
    # Ensure correct column names matching the training set
    expected_cols = [
        "Income", "Age", "Experience", "Married/Single", 
        "House_Ownership", "Car_Ownership", "Profession", 
        "CITY", "STATE", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS"
    ]
    
    # Verify all columns are present
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in input data: {missing_cols}")
        
    # Reorder columns to match original dataset
    df = df[expected_cols]
    
    # 4. Transform features using preprocessor
    transformed_features = preprocessor.transform(df)
    
    # 5. Predict class and probability
    pred = model.predict(transformed_features)[0]
    prob = model.predict_proba(transformed_features)[0][1]
    
    return pred, prob

def main():
    parser = argparse.ArgumentParser(description="Predict Risk Flag for a loan applicant.")
    
    # Input fields
    parser.add_argument("--income", type=int, default=1303834, help="Applicant Income")
    parser.add_argument("--age", type=int, default=23, help="Applicant Age")
    parser.add_argument("--experience", type=int, default=3, help="Years of work experience")
    parser.add_argument("--married", type=str, default="single", choices=["single", "married"], help="Marital Status")
    parser.add_argument("--house", type=str, default="rented", choices=["rented", "owned", "norent_noown"], help="House Ownership status")
    parser.add_argument("--car", type=str, default="no", choices=["yes", "no"], help="Car Ownership status")
    parser.add_argument("--profession", type=str, default="Software_Developer", help="Applicant Profession")
    parser.add_argument("--city", type=str, default="Rewa", help="City name")
    parser.add_argument("--state", type=str, default="Madhya_Pradesh", help="State name")
    parser.add_argument("--job_yrs", type=int, default=3, help="Years in current job")
    parser.add_argument("--house_yrs", type=int, default=13, help="Years in current house")
    parser.add_argument("--model", type=str, default="rf", choices=["rf", "lr"], help="Model type to use: rf (Random Forest) or lr (Logistic Regression)")
    
    args = parser.parse_args()
    
    # Map raw arguments to dataset-standard values
    input_data = {
        "Income": args.income,
        "Age": args.age,
        "Experience": args.experience,
        "Married/Single": args.married.lower(),  # Needs to match married / single
        "House_Ownership": args.house.lower(),  # E.g. rented / owned / norent_noown
        "Car_Ownership": args.car.lower(),  # yes / no
        "Profession": args.profession,
        "CITY": args.city,
        "STATE": args.state,
        "CURRENT_JOB_YRS": args.job_yrs,
        "CURRENT_HOUSE_YRS": args.house_yrs
    }
    
    print(f"\n--- Input Applicant Data ---")
    for k, v in input_data.items():
        print(f"{k}: {v}")
        
    try:
        model_name = "Random Forest" if args.model == "rf" else "Logistic Regression"
        print(f"\nRunning prediction using {model_name}...")
        
        prediction, probability = make_prediction(input_data, args.model)
        
        print(f"\n--- Prediction Result ---")
        print(f"Risk Flag: {prediction} ({'HIGH RISK / Default likely' if prediction == 1 else 'LOW RISK / Safe applicant'})")
        print(f"Risk Probability: {probability:.4f} ({probability * 100:.2f}%)")
        
    except Exception as e:
        print(f"\nError occurred during prediction: {str(e)}")

if __name__ == "__main__":
    main()
