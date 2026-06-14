import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score

def evaluate_model(model, X_test, y_test, model_name):
    print(f"\n=================== Evaluating Model: {model_name} ===================")
    
    # Predict classes and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC AUC": roc_auc
    }

def main():
    workspace_dir = "d:/Projects for ml"
    artifacts_dir = os.path.join(workspace_dir, "artifacts")
    
    # 1. Load splits and preprocessor
    train_path = os.path.join(artifacts_dir, "train.csv")
    test_path = os.path.join(artifacts_dir, "test.csv")
    preprocessor_path = os.path.join(artifacts_dir, "preprocessor.joblib")
    
    print(f"Loading data from {train_path} and {test_path}...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Loading preprocessor from {preprocessor_path}...")
    preprocessor = joblib.load(preprocessor_path)
    
    # Separate features and target
    target_col = "Risk_Flag"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    # 2. Transform Features
    print("Transforming training features...")
    X_train_transformed = preprocessor.transform(X_train)
    print("Transforming testing features...")
    X_test_transformed = preprocessor.transform(X_test)
    
    print(f"Transformed features shape: {X_train_transformed.shape}")
    
    # 3. Train RandomForestClassifier (Main Model)
    # n_estimators=100, max_depth=15 limits memory size and training time while being very strong
    print("\nTraining RandomForestClassifier (class_weight='balanced')...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=15, 
        class_weight="balanced", 
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X_train_transformed, y_train)
    
    # Save Random Forest model
    rf_model_path = os.path.join(artifacts_dir, "randomforest_model.joblib")
    joblib.dump(rf_model, rf_model_path)
    print(f"Saved RandomForest model to {rf_model_path}")
    
    # Evaluate Random Forest
    rf_results = evaluate_model(rf_model, X_test_transformed, y_test, "Random Forest")
    
    # 4. Train LogisticRegression (Comparison Model)
    print("\nTraining LogisticRegression (class_weight='balanced')...")
    lr_model = LogisticRegression(
        class_weight="balanced", 
        max_iter=1000, 
        random_state=42
    )
    lr_model.fit(X_train_transformed, y_train)
    
    # Save Logistic Regression model
    lr_model_path = os.path.join(artifacts_dir, "logisticregression_model.joblib")
    joblib.dump(lr_model, lr_model_path)
    print(f"Saved LogisticRegression model to {lr_model_path}")
    
    # Evaluate Logistic Regression
    lr_results = evaluate_model(lr_model, X_test_transformed, y_test, "Logistic Regression")
    
    # 5. Model Comparison Summary
    results_df = pd.DataFrame([rf_results, lr_results])
    print("\n=================== MODEL COMPARISON SUMMARY ===================")
    print(results_df.to_string(index=False))
    
    # Save metrics to JSON for the Streamlit UI to display
    metrics_path = os.path.join(artifacts_dir, "model_comparison_metrics.json")
    results_df.to_json(metrics_path, orient="records", indent=4)
    print(f"\nSaved comparison metrics JSON to {metrics_path}")

if __name__ == "__main__":
    main()
