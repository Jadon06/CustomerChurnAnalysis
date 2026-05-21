import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")
yes_no_cols = [c for c in df.columns if df[c].isin(["Yes", "No", "No internet service", "No phone service"]).all()]
df[yes_no_cols] = (df[yes_no_cols] == "Yes").astype(int)

# Contract legend: {"Month-to-month": 0, "One year": 1, "Two year": 2}
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
df["Contract"] = df["Contract"].map(contract_map)

# PaymentMethod leegnd: {"Electronic check": 0, "Mailed check": 1, "Bank transfer (automatic)": 2, "Credit card (automatic)": 3}
payment_map = {v: i for i, v in enumerate(df["PaymentMethod"].unique())}
df["PaymentMethod"] = df["PaymentMethod"].map(payment_map)

# gender legend: {"Female": 0, "Male": 1}
gender_map = {"Female": 0, "Male": 1}
df["gender"] = df["gender"].map(gender_map)

# InternetService legend: {"No": 0, "DSL": 1, "Fiber optic": 2}
internet_map = {"No": 0, "DSL": 1, "Fiber optic": 2}
df["InternetService"] = df["InternetService"].map(internet_map)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

print(df.head())
print(df.shape)