# Loan Default Risk Prediction ML Project

An end-to-end Machine Learning pipeline to predict the `Risk_Flag` (whether a customer will default on a loan or pose a high risk) using the **Loan Prediction** dataset of 252,000 records.

This project implements a **RandomForestClassifier** as the main model and compares it with a **LogisticRegression** baseline. It includes data preprocessing pipelines, CLI prediction scripts, a detailed Jupyter Notebook walkthrough, and an interactive Streamlit web application.

---

## Project Structure

```
d:/Projects for ml/
│
├── artifacts/              # Directory to store trained models, encoders, and metrics
│   ├── categories.json     # Unique category values for dropdown inputs
│   ├── train.csv / test.csv # Stratified train and test dataset splits
│   ├── preprocessor.joblib # Fitted preprocessing transformer pipeline
│   ├── randomforest_model.joblib # Trained Random Forest model
│   ├── logisticregression_model.joblib # Trained Logistic Regression model
│   └── model_comparison_metrics.json # Performance metrics of both models
│
├── src/                    # Source code for the ML pipeline
│   ├── __init__.py
│   ├── preprocess.py       # Data cleaning, target encoding, scaling, splitting
│   ├── train.py            # Model training, evaluation, and saving
│   └── predict.py          # Command-line prediction tool
│
├── notebook.ipynb          # Jupyter Notebook with EDA, modeling, and comparison plots
├── app.py                  # Streamlit web application
├── requirements.txt        # Python library dependencies
└── README.md               # Setup and usage guide (this file)
```

---

## Setup & Installation

Ensure you have Python 3.10+ installed. Install the required libraries by running:

```bash
pip install -r requirements.txt
```

---

## How to Run

### Step 1: Preprocessing & Data Splitting
Run the preprocessing script to clean the data, create stratified train/test splits, and save the fitted preprocessing pipeline:

```bash
python src/preprocess.py
```

This will generate `train.csv`, `test.csv`, `preprocessor.joblib`, and `categories.json` in the `artifacts/` folder.

### Step 2: Model Training & Comparison
Train the Random Forest and Logistic Regression models and print their validation metrics:

```bash
python src/train.py
```

This trains both models using class-weight balancing, prints a comparative summary (Accuracy, Precision, Recall, F1-Score, and ROC AUC), and saves the trained models to `artifacts/`.

---

## Make Predictions

### 🔮 Option A: Interactive Web Dashboard (Streamlit App)
Launch the beautiful, user-friendly Streamlit web app:

```bash
streamlit run app.py
```

Open the local address printed in the terminal (usually `http://localhost:8501`) in your browser to:
- Fill out applicant information (via slider and dropdown widgets) and predict risk.
- Switch between models (Random Forest vs. Logistic Regression) to compare prediction probabilities.
- View training performance graphs, confusion matrices, and feature importances.

### 💻 Option B: Command Line (CLI Tool)
You can run predictions directly from the command line:

```bash
python src/predict.py --income 2000000 --age 35 --experience 10 --married married --house owned --car yes --profession Physician --city Rewa --state Madhya_Pradesh --job_yrs 5 --house_yrs 12 --model rf
```

#### CLI Parameters:
- `--income`: Annual income (default: 1303834)
- `--age`: Applicant age (default: 23)
- `--experience`: Years of total experience (default: 3)
- `--married`: Marital status (`single` / `married`, default: `single`)
- `--house`: House ownership (`rented` / `owned` / `norent_noown`, default: `rented`)
- `--car`: Car ownership (`yes` / `no`, default: `no`)
- `--profession`: Profession name (default: `Software_Developer`)
- `--city`: City name (default: `Rewa`)
- `--state`: State name (default: `Madhya_Pradesh`)
- `--job_yrs`: Years in current job (default: 3)
- `--house_yrs`: Years in current house (default: 13)
- `--model`: Model to use (`rf` for Random Forest, `lr` for Logistic Regression, default: `rf`)

---

## Analysis & Walkthrough Notebook

If you want to view a step-by-step Jupyter Notebook containing the data exploration, training curves, ROC curve plots, and feature importances:

```bash
jupyter notebook notebook.ipynb
```
*(Or open it in your preferred IDE, such as VS Code)*
