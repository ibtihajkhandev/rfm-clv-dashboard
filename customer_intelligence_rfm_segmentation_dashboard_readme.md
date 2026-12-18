# Customer Intelligence & RFM Segmentation Dashboard

An end-to-end customer analytics, segmentation, and predictive modeling web application built on the **Online Retail II** dataset. This project combines unsupervised **K-Means RFM clustering** with a **two-stage predictive pipeline**—estimating return likelihood (classification) and expected spend (regression)—inside an interactive **Streamlit** dashboard with live multi-currency switching.

---

## Key Features

- **RFM Customer Segmentation:** Groups customers into actionable cohorts (e.g., *At Risk*, *High-Value*, *Loyal*, and *Emerging*) using K-Means clustering on standardized RFM features.
- **Return Likelihood & Expected Spend (2-Stage Pipeline):**
  - **Classification:** Predicts the probability of a customer returning within a 90-day horizon.
  - **Regression:** Estimates the expected purchase value for prioritized customer targeting.
- **Interactive Scenario Controls:** Adjust Recency, Frequency, and Monetary sliders to test what-if scenarios and see real-time shifts in predictions and segments.
- **Multi-Currency Switcher:** Seamlessly toggle monetary values between **GBP (`£`)**, **USD (`$`)**, and **PKR (`Rs.`)**.
- **Deployment-Ready Artifacts:** Loads pre-trained `scikit-learn` models and precomputed customer segment data directly for fast inference.

---

## Tech Stack

- **Frontend / Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`KMeans`, `HistGradientBoostingClassifier`, Regression, `StandardScaler`), Joblib
- **Visualizations:** Plotly

---

## Project Structure

```text
.
├── app.py                  # Streamlit dashboard, UI controls, currency switcher, and inference logic
├── customer_segments.csv   # Precomputed RFM segments and customer summary data
├── kmeans_rfm_model.pkl    # Trained K-Means clustering model
├── rfm_scaler.pkl          # Feature scaler used during RFM preprocessing
├── churn_clf_model.pkl     # Classification model for 90-day return / churn probability
├── spend_reg_model.pkl     # Regression model for expected customer spend
└── requirements.txt        # Pinned Python dependencies for local & Streamlit Cloud deployment
```

---

## Methodology

1. **Data Cleaning & Feature Engineering:** Filtered invalid/cancelled transactions, handled missing customer identifiers, and engineered **Recency**, **Frequency**, and **Monetary (RFM)** metrics from the Online Retail II dataset.
2. **Unsupervised Segmentation:** Standardized RFM features using `rfm_scaler.pkl` and trained `kmeans_rfm_model.pkl` to assign distinct customer cohorts.
3. **Two-Stage Predictive Modeling:**
   - **Stage 1 (`churn_clf_model.pkl`):** Binary classification using `HistGradientBoostingClassifier` to estimate 90-day customer return probability.
   - **Stage 2 (`spend_reg_model.pkl`):** Regression modeling to estimate expected spend per customer.
4. **Interactive Web App (`app.py`):** Integrated all models into a live Streamlit interface featuring dynamic sliders, interactive Plotly charts, and instant currency conversion.

---

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/rfm-clv-dashboard.git
   cd rfm-clv-dashboard
   ```

2. **Install dependencies:**
   *(Ensure the `scikit-learn` version matches the training environment to avoid pickle/joblib compatibility issues.)*
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## Deployment Notes (Streamlit Cloud)

- Always populate `requirements.txt` and **pin `scikit-learn`** (e.g., `scikit-learn==1.6.1`) to match the exact version used when saving the `.pkl` files in Colab/local environment. This prevents `ModuleNotFoundError` during deserialization.
- Keep all `.pkl` artifacts and `customer_segments.csv` in the repository root path expected by `load_artifacts()` in `app.py`.
- After pushing any updates to `requirements.txt` or model artifacts, go to **Manage app → Reboot app** on Streamlit Cloud.

---

## Future Improvements

- Add a dedicated **Model Card** section displaying evaluation metrics (ROC-AUC, Precision/Recall, Silhouette Score, MAE/RMSE) and dataset date ranges.
- Connect a live FX exchange rate API for dynamic `GBP` / `USD` / `PKR` conversion.
- Add automated schema and version compatibility checks prior to model loading.