import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Loan Default Risk Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich premium aesthetics
st.markdown("""
<style>
    /* Main body background and font - Light Theme Yellow & Light Blue */
    .stApp {
        background: linear-gradient(135deg, #fffbeb 0%, #e0f2fe 100%);
        color: #0f172a;
        font-family: 'Inter', system-ui, sans-serif;
    }
    
    /* Header styling */
    .header-container {
        text-align: center;
        padding: 2rem 0;
        background: rgba(255, 255, 255, 0.6);
        border-radius: 16px;
        backdrop-filter: blur(8px);
        border: 1px solid rgba(2, 132, 199, 0.15);
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .main-title {
        background: linear-gradient(90deg, #0284c7 0%, #d97706 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
    }
    .sub-title {
        color: #475569;
        font-size: 1.1rem;
        font-weight: 400;
        margin-top: 0.5rem;
    }
    
    /* Custom metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.75);
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid rgba(2, 132, 199, 0.15);
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0284c7;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Glassmorphism Cards for predictions */
    .prediction-card-safe {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(209, 250, 229, 0.25) 100%);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(16, 185, 129, 0.5);
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(16, 185, 129, 0.08);
        backdrop-filter: blur(4px);
        color: #065f46;
    }
    .prediction-card-risk {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.08) 0%, rgba(254, 226, 226, 0.25) 100%);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(239, 68, 68, 0.5);
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(239, 68, 68, 0.08);
        backdrop-filter: blur(4px);
        color: #991b1b;
    }
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    /* Input Form container styling */
    .form-container {
        background: rgba(255, 255, 255, 0.55);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(2, 132, 199, 0.15);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    /* Style tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.5);
        border-radius: 8px;
        color: #475569;
        padding: 0px 24px;
        border: 1px solid rgba(2, 132, 199, 0.1);
        transition: all 0.3s;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(2, 132, 199, 0.1) !important;
        color: #0284c7 !important;
        border: 1px solid rgba(2, 132, 199, 0.3) !important;
    }
    
    /* Fix label text visibility for Streamlit input widgets */
    .stWidgetFormLabel, label, [data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load models and categories
@st.cache_resource
def load_ml_assets():
    artifacts_dir = "artifacts"
    
    preprocessor = joblib.load(os.path.join(artifacts_dir, "preprocessor.joblib"))
    rf_model = joblib.load(os.path.join(artifacts_dir, "randomforest_model.joblib"))
    lr_model = joblib.load(os.path.join(artifacts_dir, "logisticregression_model.joblib"))
    
    with open(os.path.join(artifacts_dir, "categories.json"), "r") as f:
        categories = json.load(f)
        
    # Inject 'Others' into Profession categories if not present
    if "Others" not in categories["Profession"]:
        categories["Profession"].append("Others")
        categories["Profession"].sort()
        
    with open(os.path.join(artifacts_dir, "model_comparison_metrics.json"), "r") as f:
        metrics = json.load(f)
        
    return preprocessor, rf_model, lr_model, categories, metrics

try:
    preprocessor, rf_model, lr_model, categories, metrics = load_ml_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error(f"Error loading model artifacts: {str(e)}. Please run `src/preprocess.py` and `src/train.py` first.")

# Header
st.markdown("""
<div class="header-container">
    <h1 class="main-title">💳 Loan Default Risk Predictor</h1>
    <p class="sub-title">Evaluate applicant default risk using advanced machine learning models trained on 252k customer records</p>
</div>
""", unsafe_allow_html=True)

if assets_loaded:
    # Sidebar
    st.sidebar.markdown("### ⚙️ Model Settings")
    selected_model_type = st.sidebar.selectbox(
        "Choose Classifier",
        ["Random Forest (Main)", "Logistic Regression (Comparison)"],
        index=0,
        help="Random Forest offers significantly higher predictive performance (AUC: ~0.90) compared to Logistic Regression."
    )
    
    # Map selection to actual model
    model = rf_model if "Random Forest" in selected_model_type else lr_model
    model_key = "rf" if "Random Forest" in selected_model_type else "lr"
    
    # Sidebar Stats
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset Demographics")
    st.sidebar.info(
        "**Dataset Size:** 252,000 Rows\n\n"
        "**Imbalance:**\n"
        "- Class 0 (No Risk): 87.7%\n"
        "- Class 1 (Risk): 12.3%\n\n"
        "Models trained with class-weight balancing."
    )
    
    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["🔮 Single Predictor", "📊 Model Comparison", "🔍 Data Insights"])
    
    # ---------------- TAB 1: SINGLE PREDICTOR ----------------
    with tab1:
        st.write("Enter the applicant details below to estimate default probability and risk flag.")
        
        with st.container(border=True):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                income = st.number_input("Applicant Annual Income ($)", min_value=10000, max_value=10000000, value=1300000, step=50000)
                age = st.slider("Age", min_value=18, max_value=100, value=35)
                experience = st.slider("Work Experience (Years)", min_value=0, max_value=25, value=8)
                
            with col2:
                married = st.selectbox("Marital Status", categories["Married/Single"])
                house = st.selectbox("House Ownership", categories["House_Ownership"])
                car = st.selectbox("Car Ownership", categories["Car_Ownership"])
                
            with col3:
                # Set 'Others' as default selected option for Profession
                default_prof_idx = categories["Profession"].index("Others") if "Others" in categories["Profession"] else 0
                profession = st.selectbox("Profession (Occupation)", categories["Profession"], index=default_prof_idx)
                city = st.selectbox("City", categories["CITY"])
                state = st.selectbox("State", categories["STATE"])
                
            col_yrs_1, col_yrs_2 = st.columns(2)
            with col_yrs_1:
                job_yrs = st.slider("Years in Current Job", min_value=0, max_value=25, value=5)
            with col_yrs_2:
                house_yrs = st.slider("Years in Current House", min_value=0, max_value=25, value=12)
            
        # Prediction triggers
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Analyze Loan Risk", type="primary", use_container_width=True):
            input_df = pd.DataFrame([{
                "Income": income,
                "Age": age,
                "Experience": experience,
                "Married/Single": married,
                "House_Ownership": house,
                "Car_Ownership": car,
                "Profession": profession,
                "CITY": city,
                "STATE": state,
                "CURRENT_JOB_YRS": job_yrs,
                "CURRENT_HOUSE_YRS": house_yrs
            }])
            
            # Reorder columns to match fit
            expected_cols = [
                "Income", "Age", "Experience", "Married/Single", 
                "House_Ownership", "Car_Ownership", "Profession", 
                "CITY", "STATE", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS"
            ]
            input_df = input_df[expected_cols]
            
            # Run prediction
            transformed = preprocessor.transform(input_df)
            pred = model.predict(transformed)[0]
            prob = model.predict_proba(transformed)[0][1]
            
            st.markdown("### Analysis Result")
            if pred == 0:
                st.markdown(f"""
                <div class="prediction-card-safe">
                    <div class="result-title">✅ LOW RISK APPLICANT</div>
                    <p style="font-size: 1.1rem; color: #a7f3d0; margin: 0;">
                        The model predicts this applicant is <strong>safe</strong> and unlikely to default.
                    </p>
                    <p style="font-size: 2.5rem; font-weight: 800; margin-top: 1rem; color: #10b981; margin-bottom: 0;">
                        {prob*100:.2f}% <span style="font-size: 1.2rem; font-weight: 400; color: #a7f3d0;">Risk Probability</span>
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-card-risk">
                    <div class="result-title">⚠️ HIGH RISK APPLICANT</div>
                    <p style="font-size: 1.1rem; color: #fecaca; margin: 0;">
                        The model predicts this applicant poses a <strong>high risk</strong> of defaulting.
                    </p>
                    <p style="font-size: 2.5rem; font-weight: 800; margin-top: 1rem; color: #ef4444; margin-bottom: 0;">
                        {prob*100:.2f}% <span style="font-size: 1.2rem; font-weight: 400; color: #fecaca;">Risk Probability</span>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
    # ---------------- TAB 2: MODEL COMPARISON ----------------
    with tab2:
        st.write("Compare the performance metrics between the two models on the stratified test set (50,400 rows).")
        
        # Display cards for comparison
        col_m1, col_m2 = st.columns(2)
        
        rf_metrics = next(item for item in metrics if "Random Forest" in item["Model"])
        lr_metrics = next(item for item in metrics if "Logistic Regression" in item["Model"])
        
        with col_m1:
            st.markdown(
                "<div style='background: rgba(56, 189, 248, 0.05); padding: 1.5rem; border-radius: 12px; border: 1px solid rgba(56, 189, 248, 0.2);'>"
                "<h3 style='color: #38bdf8; margin-top:0;'>🌲 Random Forest (Main Model)</h3>"
                f"<ul>"
                f"<li><strong>ROC AUC (Overall Discriminative Power):</strong> {rf_metrics['ROC AUC']:.4f}</li>"
                f"<li><strong>F1-Score:</strong> {rf_metrics['F1-Score']:.4f}</li>"
                f"<li><strong>Recall (True Positive Rate):</strong> {rf_metrics['Recall']:.4f}</li>"
                f"<li><strong>Precision:</strong> {rf_metrics['Precision']:.4f}</li>"
                f"<li><strong>Accuracy:</strong> {rf_metrics['Accuracy']:.4f}</li>"
                f"</ul>"
                "</div>",
                unsafe_allow_html=True
            )
            
        with col_m2:
            st.markdown(
                "<div style='background: rgba(239, 68, 68, 0.05); padding: 1.5rem; border-radius: 12px; border: 1px solid rgba(239, 68, 68, 0.2);'>"
                "<h3 style='color: #ef4444; margin-top:0;'>📈 Logistic Regression (Baseline)</h3>"
                f"<ul>"
                f"<li><strong>ROC AUC (Overall Discriminative Power):</strong> {lr_metrics['ROC AUC']:.4f}</li>"
                f"<li><strong>F1-Score:</strong> {lr_metrics['F1-Score']:.4f}</li>"
                f"<li><strong>Recall (True Positive Rate):</strong> {lr_metrics['Recall']:.4f}</li>"
                f"<li><strong>Precision:</strong> {lr_metrics['Precision']:.4f}</li>"
                f"<li><strong>Accuracy:</strong> {lr_metrics['Accuracy']:.4f}</li>"
                f"</ul>"
                "</div>",
                unsafe_allow_html=True
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Plot comparison chart
        st.markdown("### Performance Metrics Comparison")
        plot_df = pd.DataFrame(metrics).melt(id_vars="Model", var_name="Metric", value_name="Score")
        
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette=["#0284c7", "#f59e0b"], ax=ax)
        ax.set_ylim(0, 1.05)
        ax.set_title("Model Metrics Comparison (Test Dataset)", fontsize=12, fontweight='bold', pad=15)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        
        # Customize style for light theme matching
        fig.patch.set_facecolor('#fffbeb')
        ax.set_facecolor('#ffffff')
        ax.xaxis.label.set_color('#0f172a')
        ax.yaxis.label.set_color('#0f172a')
        ax.tick_params(colors='#0f172a')
        ax.title.set_color('#0f172a')
        ax.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")
        legend = ax.legend(facecolor='#ffffff', edgecolor='#cbd5e1')
        for text in legend.get_texts():
            text.set_color('#0f172a')
            
        plt.tight_layout()
        st.pyplot(fig)
        
        # Feature importances for Random Forest
        st.markdown("### 🌲 RandomForest Feature Importance")
        num_cols = ["Income", "Age", "Experience", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS"]
        low_card_cat_cols = ["Married/Single", "Car_Ownership", "House_Ownership"]
        high_card_cat_cols = ["Profession", "CITY", "STATE"]
        
        # Extract features names
        low_card_encoder = preprocessor.named_transformers_['low_card']
        encoded_low_card_features = low_card_encoder.get_feature_names_out(low_card_cat_cols).tolist()
        feature_names = num_cols + encoded_low_card_features + high_card_cat_cols
        
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig_feat, ax_feat = plt.subplots(figsize=(10, 5))
        sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette="cividis", ax=ax_feat)
        ax_feat.set_title("Feature Importance in Random Forest Classifier", fontsize=12, fontweight='bold', pad=15)
        ax_feat.set_xlabel("Relative Importance")
        
        fig_feat.patch.set_facecolor('#fffbeb')
        ax_feat.set_facecolor('#ffffff')
        ax_feat.xaxis.label.set_color('#0f172a')
        ax_feat.yaxis.label.set_color('#0f172a')
        ax_feat.tick_params(colors='#0f172a')
        ax_feat.title.set_color('#0f172a')
        ax_feat.grid(True, linestyle="--", alpha=0.5, color="#cbd5e1")
        
        plt.tight_layout()
        st.pyplot(fig_feat)

    # ---------------- TAB 3: DATA INSIGHTS ----------------
    with tab3:
        st.write("A summary of properties of the dataset utilized for training.")
        
        col_i1, col_i2, col_i3 = st.columns(3)
        with col_i1:
            st.markdown(
                "<div class='metric-card'>"
                "<div class='metric-value'>252,000</div>"
                "<div class='metric-label'>Total Records</div>"
                "</div>",
                unsafe_allow_html=True
            )
        with col_i2:
            st.markdown(
                "<div class='metric-card'>"
                "<div class='metric-value'>12.30%</div>"
                "<div class='metric-label'>Default Rate (Class 1)</div>"
                "</div>",
                unsafe_allow_html=True
            )
        with col_i3:
            st.markdown(
                "<div class='metric-card'>"
                "<div class='metric-value'>11</div>"
                "<div class='metric-label'>Input Features</div>"
                "</div>",
                unsafe_allow_html=True
            )
            
        st.markdown("<br>### Features Details", unsafe_allow_html=True)
        st.markdown("""
        | Feature | Type | Cardinality / Distribution | Description |
        | --- | --- | --- | --- |
        | **Income** | Numerical | Range: $10,310 - $9,999,938 | Annual income of the applicant. |
        | **Age** | Numerical | Range: 21 - 79 | Age of the applicant. |
        | **Experience** | Numerical | Range: 0 - 20 years | Total professional work experience. |
        | **Married/Single** | Categorical | 2 states: `single`, `married` | Marital status. |
        | **House_Ownership** | Categorical | 3 states: `rented`, `owned`, `norent_noown` | Type of house ownership. |
        | **Car_Ownership** | Categorical | 2 states: `yes`, `no` | Car ownership. |
        | **Profession** | Categorical | 51 unique professions | Applicant's occupation (Target encoded). |
        | **CITY** | Categorical | 317 unique cities | City of residence (Target encoded). |
        | **STATE** | Categorical | 29 unique states | State of residence (Target encoded). |
        | **CURRENT_JOB_YRS** | Numerical | Range: 0 - 14 years | Number of years in the current job. |
        | **CURRENT_HOUSE_YRS** | Numerical | Range: 11 - 14 years | Number of years in the current residence. |
        """)
