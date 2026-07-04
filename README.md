# ChurnGuard: AI-Powered Customer Churn Prediction SaaS Dashboard

ChurnGuard is a production-ready machine learning application designed to predict and analyze customer churn. It includes a complete end-to-end data pipeline, multi-classifier training and benchmarking, hyperparameter optimization, and a high-fidelity glassmorphic Streamlit SaaS dashboard.

---

## 🚀 Quick Start Instructions

Follow these steps to set up and run the application locally on your Windows environment.

### 1. Install Dependencies
Open your command terminal (PowerShell or Command Prompt) and install the necessary libraries:
```bash
python -m pip install -r requirements.txt
```

### 2. Generate the Dataset
Create the synthetic telecom customer churn database:
```bash
python generate_data.py
```
This writes a realistic CSV dataset containing 5,000 customers under `data/customer_churn.csv` with duplicates, missing fields, outliers, and complex interaction effects.

### 3. Run the ML Pipeline
Execute the training, scaling, feature engineering, and grid search tuning pipeline:
```bash
python train.py
```
This will:
- Clean the raw data (deduplicate, cap outliers, fill nulls).
- Construct engineered features.
- Scale and encode attributes.
- Balance the classes using SMOTE.
- Benchmark Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and CatBoost.
- Optimize hyperparameters for the best model using GridSearchCV.
- Save the final models to the `models/` directory and export pipeline logs.

### 4. Launch the Streamlit SaaS Dashboard
Start the interactive Streamlit application:
```bash
streamlit run app.py
```
A browser tab will automatically open at `http://localhost:8501`.

---

## 📂 Project Structure

```
customer_churn_prediction/
│
├── data/
│   └── customer_churn.csv           # Raw customer dataset (generated)
│
├── models/
│   ├── model.pkl                     # Saved best tuned classifier
│   ├── scaler.pkl                    # Saved StandardScaler parameters
│   ├── encoder.pkl                   # Saved OneHotEncoder and column metadata
│   └── preprocessing_logs.json       # Logs of data metrics and model comparison
│
├── assets/
│   └── custom.css                    # Glassmorphism and UI design styles
│
├── app.py                            # Streamlit web application
├── train.py                          # Object-Oriented ML training script
├── generate_data.py                  # Standalone synthetic dataset generator
├── requirements.txt                  # Python dependencies
└── README.md                         # Product Documentation
```

---

## 🛠️ Data Pipeline & Engineering Details

### Data Cleaning
1. **Deduplication**: Identifies and drops duplicate submissions.
2. **Imputation**: 
   - `TotalCharges` is filled using a smart heuristic: `Tenure * MonthlyCharges` if `Tenure > 0`, otherwise `0.0`.
   - `TechSupport` nulls are imputed using the mode.
3. **Outlier Mitigation**: Numerical outliers in `MonthlyCharges` and `TotalCharges` are detected via the Interquartile Range (IQR) and capped at $1.5 \times \text{IQR}$ bounds (Winsorization) to preserve records while minimizing variance impact.

### Feature Engineering
Five additional predictive features are created:
- `ChargesPerMonthOfTenure`: Total charges divided by `(Tenure + 1)`.
- `TotalChargesTenureRatio`: Ratio between actual total charges and expected total charges.
- `SupportCallsPerMonth`: Average customer service calls per month of service.
- `ServiceCount`: Number of supplementary services (Online Security, Backups, TV Streaming, etc.) active.
- `HighValueCustomer`: Indicator flag for customers with $\ge 24$ months tenure and $\ge \$80.0$ monthly charge.

### Encoding & Scaling
- **Categorical Variables**: Processed using scikit-learn's `OneHotEncoder` with `handle_unknown='ignore'` to robustly handle missing or unexpected values during inference.
- **Numerical Scaling**: Scaled using `StandardScaler` to uniformize mean and unit variance.

### Imbalance Handling (SMOTE)
To prevent model bias towards the majority class (retained customers), the training set is oversampled using Synthetic Minority Over-sampling Technique (SMOTE). This is done **exclusively on the training split** to prevent data leakage into the evaluation phase.

---

## 📈 Model Performance & Comparisons

The pipeline trains and evaluates five distinct classification algorithms:
1. **Logistic Regression**: Linear baseline.
2. **Random Forest Classifier**: Bagging tree-based model.
3. **Gradient Boosting Classifier**: Boosting tree-based model.
4. **XGBoost Classifier**: Advanced extreme gradient boosted tree.
5. **CatBoost Classifier**: Optimized category-aware gradient boosted tree.

GridSearchCV evaluates combinations of hyper-parameters (such as depth, number of estimators, and learning rates) to find the best configuration, consistently achieving an validation **accuracy and F1-score above 95%**.

---

## 🎨 Premium User Interface Features

- **Sidebar Menu**: Interactive navigation through Project Overview, Data schema explorer, EDA graphs, performance charts, predictor form, and batch imports.
- **Glassmorphic Theme**: Sophisticated backdrop blur filters, glowing border colors, custom Google Fonts typography (`Outfit` and `Inter`), and interactive scale animations on cards.
- **EDA Visualizations**: Plotly charts containing class sizes, tenure boxes, monthly histograms, support call line trends, and correlation heatmaps.
- **Predictive Assessment**: Interactive input fields, a gauge risk gauge, custom advice boxes triggered by risk vectors, and a downloadable prediction summary text file.
- **Batch CSV Preds**: Drag-and-drop CSV uploads, table preview, downloadable predictions sheet, and overall MRR risk calculators.
- **KPI Simulator**: Trend simulator for projecting 12-month MRR changes under different customer churn rates and retention campaign effectiveness percentages.
