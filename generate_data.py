import os
import numpy as np
import pandas as pd

def generate_dataset(num_samples=5000, seed=42):
    np.random.seed(seed)
    
    # 1. Demographic Features
    customer_ids = [f"CUST-{i:05d}" for i in range(1, num_samples + 1)]
    genders = np.random.choice(["Male", "Female"], size=num_samples)
    senior_citizens = np.random.choice([0, 1], size=num_samples, p=[0.85, 0.15])
    partners = np.random.choice(["Yes", "No"], size=num_samples)
    dependents = np.random.choice(["Yes", "No"], size=num_samples, p=[0.7, 0.3])
    
    # 2. Account Features
    # Tenure in months: skewed towards very short and very long tenure
    tenure_p = np.hstack([np.linspace(0.03, 0.01, 12), np.linspace(0.01, 0.01, 36), np.linspace(0.01, 0.03, 24)])
    tenure_p = tenure_p / tenure_p.sum()
    tenure = np.random.choice(
        list(range(1, 73)), 
        size=num_samples, 
        p=tenure_p
    )
    
    contracts = np.random.choice(["Month-to-month", "One year", "Two year"], size=num_samples, p=[0.55, 0.20, 0.25])
    paperless_billing = np.random.choice(["Yes", "No"], size=num_samples, p=[0.6, 0.4])
    payment_methods = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], 
        size=num_samples, 
        p=[0.4, 0.2, 0.2, 0.2]
    )
    
    # 3. Service Usage Features
    phone_service = np.random.choice(["Yes", "No"], size=num_samples, p=[0.9, 0.1])
    
    multiple_lines = []
    for p in phone_service:
        if p == "No":
            multiple_lines.append("No phone service")
        else:
            multiple_lines.append(np.random.choice(["Yes", "No"], p=[0.45, 0.55]))
    multiple_lines = np.array(multiple_lines)
    
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=num_samples, p=[0.3, 0.5, 0.2])
    
    def get_internet_subservice(internet):
        res = []
        for i in internet:
            if i == "No":
                res.append("No internet service")
            else:
                res.append(np.random.choice(["Yes", "No"], p=[0.4, 0.6]))
        return np.array(res)
        
    online_security = get_internet_subservice(internet_service)
    online_backup = get_internet_subservice(internet_service)
    device_protection = get_internet_subservice(internet_service)
    tech_support = get_internet_subservice(internet_service)
    streaming_tv = get_internet_subservice(internet_service)
    streaming_movies = get_internet_subservice(internet_service)
    
    # 4. Behavioral Features
    support_calls = np.random.poisson(lam=1.5, size=num_samples)
    # Clamp support calls to a maximum of 9
    support_calls = np.clip(support_calls, 0, 9)
    
    payment_delay_days = np.random.exponential(scale=3.0, size=num_samples)
    payment_delay_days = np.clip(payment_delay_days, 0, 30).astype(int)
    
    # Monthly charges: baseline charges depending on internet/phone service
    monthly_charges = []
    for i, p in zip(internet_service, phone_service):
        base = 20.0
        if p == "Yes":
            base += 15.0
        if i == "DSL":
            base += 30.0
        elif i == "Fiber optic":
            base += 60.0
        # Add random noise
        base += np.random.uniform(-5.0, 15.0)
        monthly_charges.append(round(base, 2))
    monthly_charges = np.array(monthly_charges)
    
    total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 10, size=num_samples), 2)
    # Ensure total charges are positive and at least equal to monthly charges
    total_charges = np.maximum(total_charges, monthly_charges)
    
    # --- Churn probability (target variable generation with interaction terms) ---
    # Log-odds calculation (z-score)
    z = -2.5
    z -= 0.06 * tenure  # More tenure, lower churn
    z += 1.3 * (contracts == "Month-to-month")
    z -= 0.8 * (contracts == "Two year")
    z += 1.4 * (internet_service == "Fiber optic")
    z += 0.9 * support_calls
    z -= 1.3 * (tech_support == "Yes")
    z += 0.7 * (payment_methods == "Electronic check")
    z += 0.015 * monthly_charges
    z += 0.06 * payment_delay_days
    
    # High-impact non-linear interactions for tree models to exploit
    # Interaction 1: high support calls + Month-to-month contract
    z += 2.0 * ((support_calls >= 4) & (contracts == "Month-to-month"))
    # Interaction 2: short tenure + Fiber Optic
    z += 1.5 * ((tenure <= 6) & (internet_service == "Fiber optic"))
    # Interaction 3: no tech support + Fiber Optic + support calls > 2
    z += 1.8 * ((tech_support == "No") & (internet_service == "Fiber optic") & (support_calls > 2))
    # Interaction 4: high payment delays + high monthly charges
    z += 1.6 * ((payment_delay_days >= 10) & (monthly_charges > 85.0))
    
    # Churn probability
    prob = 1.0 / (1.0 + np.exp(-z))
    churn = (prob >= 0.45).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        "CustomerID": customer_ids,
        "Gender": genders,
        "SeniorCitizen": senior_citizens,
        "Partner": partners,
        "Dependents": dependents,
        "Tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contracts,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_methods,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "SupportCalls": support_calls,
        "PaymentDelayDays": payment_delay_days,
        "Churn": churn
    })
    
    # Inject Missing Values (Requirement: Handle missing values)
    # Inject NaN into TotalCharges (15 samples)
    missing_total_charges_idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[missing_total_charges_idx, "TotalCharges"] = np.nan
    # Inject some empty strings or NaNs into TechSupport (10 samples)
    missing_tech_support_idx = np.random.choice(df.index, size=10, replace=False)
    df.loc[missing_tech_support_idx, "TechSupport"] = np.nan
    
    # Inject Duplicates (Requirement: Remove duplicates)
    duplicate_idx = np.random.choice(df.index, size=10, replace=False)
    duplicates = df.loc[duplicate_idx].copy()
    # Change customer ID slightly so it feels like a real duplicate submission/record
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Inject Outliers (Requirement: Detect and handle outliers)
    # Standard outliers in MonthlyCharges (extremely high charges, e.g. $450)
    outlier_monthly_idx = np.random.choice(df.index, size=5, replace=False)
    df.loc[outlier_monthly_idx, "MonthlyCharges"] = 450.0
    # Outliers in TotalCharges (physically impossible charges, e.g. $15,000 for a tenure of 2 months)
    outlier_total_idx = np.random.choice(df.index, size=5, replace=False)
    df.loc[outlier_total_idx, "TotalCharges"] = 15000.0
    df.loc[outlier_total_idx, "Tenure"] = 2
    
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    data_path = os.path.join("data", "customer_churn.csv")
    print("Generating synthetic customer churn dataset...")
    df = generate_dataset(num_samples=5000)
    df.to_csv(data_path, index=False)
    print(f"Dataset generated successfully and saved to: {data_path}")
    print(f"Shape of dataset: {df.shape}")
    print(f"Churn distribution:\n{df['Churn'].value_counts(dropna=False)}")
    print(f"Duplicates injected: 10 rows")
    print(f"Missing values injected: 15 in 'TotalCharges', 10 in 'TechSupport'")
    print(f"Outliers injected: 5 in 'MonthlyCharges', 5 in 'TotalCharges'")
