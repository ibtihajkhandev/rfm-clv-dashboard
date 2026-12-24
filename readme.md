# Customer Intelligence & CLV Studio

**Live demo:** [rfm-clv-dashboard on Streamlit](https://rfm-clv-dashboard.streamlit.app/)

An interactive dashboard that tells a retailer **which customers are worth keeping, which are about to leave, and how much each one is likely to spend in the next 90 days.** It combines RFM segmentation with a two-stage prediction model, built on the real-world *Online Retail II* transaction data (UK online retailer, 2009–2011).

<!-- Add screenshots here: -->
<!-- ![Analytics dashboard](screenshots/dashboard.png) -->
<img width="1351" height="688" alt="Screenshot 2026-12-24 205018" src="https://github.com/user-attachments/assets/7d075291-a21a-4ca1-a679-e343c2b7acb9" />

<!-- ![Live predictor](screenshots/predictor.png) -->
<img width="1347" height="634" alt="ml" src="https://github.com/user-attachments/assets/c24303cd-e540-4c66-8ddd-dfb098923000" />

---

## The business problem

Most retailers spend the same marketing budget on every customer. That wastes money on customers who will never return and under-serves the ones who drive most of the revenue.

This project answers three practical questions:

1. **Who are my customers?** Four behavioural segments built from Recency, Frequency and Monetary value.
2. **Who will buy again soon?** The probability that a customer purchases within the next 90 days.
3. **How much are they worth?** Expected spend if they buy, and a risk-adjusted 90-day value (probability × expected spend).

Each segment comes with a recommended marketing action, so the output can be used directly by a marketing team.

## What's inside

| Tab | What it does |
|---|---|
| **Analytics Dashboard** | Customer count and revenue share per segment, RFM scatter map, segment summary table, headline KPIs |
| **Live Customer Predictor** | Enter Recency, Tenure, Frequency and Monetary values to get the segment, 90-day return probability, expected spend, risk-adjusted CLV and a recommended action |

The currency can be switched between GBP, USD and PKR (approximate fixed exchange rates; the source data is in GBP).

## Segments

| Segment | Meaning | Recommended action |
|---|---|---|
| Champions (VIP) | Recent, frequent, high spenders | Retention, early access, referral rewards |
| Potential Loyalists | Recently active, still growing | Personalised offers, membership trial |
| At Risk | Used to buy well, now going quiet | Win-back campaign with a time-limited offer |
| Lost / Hibernating | Inactive for a long time | Low-cost automated re-engagement only |

## Models and results

| Model | Purpose | Result |
|---|---|---|
| K-Means (k = 4) on log-scaled RFM | Customer segmentation | Silhouette score 0.365 |
| `HistGradientBoostingClassifier` | Will the customer buy in the next 90 days? | Accuracy 74.3%, ROC-AUC 0.811 |
| Regressor on log-transformed spend | How much will an active buyer spend? | R² 0.368 (log scale), MAE about £419 |

**Honest read of the results:** the classifier is useful for ranking customers by likelihood to return. The spend regressor is weaker, because spend in this wholesale-heavy dataset is very skewed, so its output should be used as a rough estimate and not an exact forecast.

Features used by the prediction models: Recency, Tenure, Frequency, Monetary, Average Order Value, Purchase Rate.

## Method in brief

1. **Cleaning:** removed duplicates, cancelled invoices, non-positive quantities and prices, and rows without a Customer ID.
2. **Time-based setup:** a cutoff date is chosen 90 days before the end of the data. Features are built only from transactions *before* the cutoff, and the targets (bought again? how much?) come from the 90 days *after* it, so the model never sees the future.
3. **Segmentation:** log transform, standardise, K-Means with k = 4.
4. **Prediction:** a classifier for purchase probability and a regressor for expected spend, trained on the same feature set.
5. **App:** trained models are saved with Joblib and loaded by Streamlit for instant inference.

The full training code is in [`notebooks/RFM_CLV_Training.ipynb`](notebooks/RFM_CLV_Training.ipynb).

## Tech stack

Python, Pandas, NumPy, scikit-learn, Plotly, Streamlit, Joblib

## Project structure

```text
.
├── app.py                      # Streamlit app
├── notebooks/
│   └── RFM_CLV_Training.ipynb  # Cleaning, features, training, evaluation
├── customer_segments.csv       # Precomputed segments for the dashboard
├── kmeans_rfm_model.pkl        # Segmentation model
├── rfm_scaler.pkl              # Scaler used before K-Means
├── churn_clf_model.pkl         # 90-day purchase classifier
├── spend_reg_model.pkl         # Expected-spend regressor
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/ibtihajkhandev/rfm-clv-dashboard.git
cd rfm-clv-dashboard
pip install -r requirements.txt
streamlit run app.py
```

`scikit-learn` is pinned to the version used to save the `.pkl` files. Using a different version can break model loading.

## Limitations and next steps

- Built on one retailer's historical data; results on another business will differ until the models are retrained on their data.
- Exchange rates are fixed approximations.
- **Planned:** upload your own transaction CSV and get segments and predictions for your customers.

## Data

[Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii), licensed CC BY 4.0.
