import pandas as pd
import numpy as np
import re
import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("=" * 55)
print("       EMPLOYEE SALARY PREDICTION SYSTEM")
print("=" * 55)


JOB_POSITIONS = [
    "CEO",
    "CTO",
    "CFO",
    "Managing Director",
    "General Manager",
    "Senior Software Engineer",
    "IT Director",
    "Senior Data Scientist",
    "Human Resources Director",
    "Operations Director"
]


def normalize_text(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def clean_education(value):
    value = str(value).strip().lower()

    education_map = {
        "bachelor's degree": "Bachelor's",
        "bachelors degree": "Bachelor's",
        "bachelor's": "Bachelor's",
        "bachelors": "Bachelor's",
        "bachelor": "Bachelor's",
        "master's degree": "Master's",
        "masters degree": "Master's",
        "master's": "Master's",
        "masters": "Master's",
        "master": "Master's",
        "phd": "PhD",
        "ph.d.": "PhD",
        "doctorate": "PhD",
        "high school": "High School",
        "high school diploma": "High School"
    }

    return education_map.get(value, value.title())


def clean_job_position(value):
    normalized = normalize_text(value)

    for position in JOB_POSITIONS:
        if normalized == normalize_text(position):
            return position

    return str(value).strip()


print("\nLoading dataset from Kaggle...")

try:
    data = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "mohithsairamreddy/salary-data",
        "Salary_Data.csv"
    )
    print("Dataset loaded successfully!")
except Exception as e:
    print("\nERROR: Unable to load Kaggle dataset.")
    print("Details:", e)
    raise SystemExit


data.columns = data.columns.str.strip()

required_columns = [
    "Education Level",
    "Job Title",
    "Years of Experience",
    "Salary"
]

for column in required_columns:
    if column not in data.columns:
        print(f"\nERROR: Missing column: {column}")
        print("Available columns:", list(data.columns))
        raise SystemExit

data = data[required_columns].copy()
data.rename(columns={"Job Title": "Job Position"}, inplace=True)

data["Years of Experience"] = pd.to_numeric(
    data["Years of Experience"], errors="coerce"
)

data["Salary"] = pd.to_numeric(
    data["Salary"], errors="coerce"
)

data.dropna(inplace=True)

data["Education Level"] = data["Education Level"].apply(clean_education)
data["Job Position"] = data["Job Position"].apply(clean_job_position)

data = data[
    (data["Years of Experience"] >= 0) &
    (data["Salary"] > 0)
]

data = data[
    data["Job Position"].isin(JOB_POSITIONS)
].copy()

data.reset_index(drop=True, inplace=True)


print("\nDATASET INFORMATION")
print("-" * 55)
print("Total valid records:", len(data))

if len(data) < 10:
    print("\nNot enough records for model training.")
    raise SystemExit

available_positions = [
    position for position in JOB_POSITIONS
    if position in data["Job Position"].unique()
]

available_education = sorted(data["Education Level"].unique())

print("\nJOB POSITION RECORDS")
print("-" * 55)
for i, position in enumerate(JOB_POSITIONS, 1):
    count = len(data[data["Job Position"] == position])
    status = "Available" if count > 0 else "No training records"
    print(f"{i}. {position}: {count} records ({status})")

print("\nAVAILABLE EDUCATION LEVELS")
for i, level in enumerate(available_education, 1):
    print(f"{i}. {level}")


X = data[["Education Level", "Job Position", "Years of Experience"]]
y = data["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\nDATASET SPLITTING")
print("-" * 55)
print("Training records:", len(X_train))
print("Testing records :", len(X_test))


categorical_features = ["Education Level", "Job Position"]
numerical_features = ["Years of Experience"]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ("numerical", StandardScaler(), numerical_features)
    ]
)

X_full_matrix = preprocessor.fit_transform(X)
X_train_matrix = preprocessor.fit_transform(X_train)
X_test_matrix = preprocessor.transform(X_test)

print("\n" + "=" * 55)
print("        MATRIX & LINEAR ALGEBRA ANALYSIS")
print("=" * 55)
print(f"Full Dataset Matrix Shape  : {X_full_matrix.shape} (Samples x Features)")
print(f"Training Matrix Shape      : {X_train_matrix.shape}")
print(f"Matrix Rank (Training Set) : {np.linalg.matrix_rank(X_train_matrix)}")

cov_matrix = np.cov(X_train_matrix, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print(f"Covariance Matrix Shape    : {cov_matrix.shape}")
print(f"Top 5 Eigenvalues          : {np.round(eigenvalues[:5], 4)}")


full_model = LinearRegression()
full_model.fit(X_train_matrix, y_train)
full_predictions = full_model.predict(X_test_matrix)

full_r2 = r2_score(y_test, full_predictions)
full_mae = mean_absolute_error(y_test, full_predictions)
full_mse = mean_squared_error(y_test, full_predictions)
full_rmse = np.sqrt(full_mse)

print("\n" + "=" * 55)
print("        FULL MODEL EVALUATION (ALL FEATURES)")
print("=" * 55)
print(f"Features Used   : {X_train_matrix.shape[1]}")
print(f"R-squared Score : {full_r2:.4f} ({full_r2 * 100:.2f}%)")
print(f"MAE             : {full_mae:,.2f}")
print(f"MSE             : {full_mse:,.2f}")
print(f"RMSE            : {full_rmse:,.2f}")


pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_matrix)
X_test_pca = pca.transform(X_test_matrix)

pca_model = LinearRegression()
pca_model.fit(X_train_pca, y_train)
pca_predictions = pca_model.predict(X_test_pca)

pca_r2 = r2_score(y_test, pca_predictions)
pca_mae = mean_absolute_error(y_test, pca_predictions)
pca_mse = mean_squared_error(y_test, pca_predictions)
pca_rmse = np.sqrt(pca_mse)

print("\n" + "=" * 55)
print("      PCA MODEL EVALUATION (95% VARIANCE RETAINED)")
print("=" * 55)
print(f"Components Kept : {pca.n_components_} ({np.sum(pca.explained_variance_ratio_) * 100:.2f}% variance)")
print(f"R-squared Score : {pca_r2:.4f} ({pca_r2 * 100:.2f}%)")
print(f"MAE             : {pca_mae:,.2f}")
print(f"MSE             : {pca_mse:,.2f}")
print(f"RMSE            : {pca_rmse:,.2f}")


comparison = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Full Model Pred": full_predictions,
    "PCA Model Pred": pca_predictions
})

print("\nACTUAL VS PREDICTED SALARY (FIRST 10 TEST RECORDS)")
print("-" * 55)
print(comparison.head(10).to_string(index=False))


while True:
    print("\n" + "=" * 55)
    print("           EMPLOYEE SALARY PREDICTION")
    print("=" * 55)

    print("\nEDUCATION LEVEL")
    for i, education in enumerate(available_education, 1):
        print(f"{i}. {education}")

    try:
        education_choice = int(input("\nSelect Education Level: "))
        if not 1 <= education_choice <= len(available_education):
            print("Invalid education selection.")
            continue
        education = available_education[education_choice - 1]
    except ValueError:
        print("Please enter a valid number.")
        continue

    print("\nJOB POSITION")
    for i, position in enumerate(JOB_POSITIONS, 1):
        print(f"{i}. {position}")

    try:
        position_choice = int(input("\nSelect Job Position (1-10): "))
        if not 1 <= position_choice <= 10:
            print("Invalid selection. Please choose from 1 to 10.")
            continue

        job_position = JOB_POSITIONS[position_choice - 1]

        if job_position not in available_positions:
            print(f"\nWARNING: {job_position} has no training records in the dataset.")
            print("Please select a position with available records.")
            continue
    except ValueError:
        print("Please enter a valid number.")
        continue

    try:
        experience = float(input("\nEnter Years of Experience: "))
        if not np.isfinite(experience) or experience < 0:
            print("Experience must be a valid non-negative number.")
            continue

        min_exp = data["Years of Experience"].min()
        max_exp = data["Years of Experience"].max()
        if experience < min_exp or experience > max_exp:
            print(f"Please enter experience between {min_exp:g} and {max_exp:g} years.")
            continue
    except ValueError:
        print("Please enter a valid number.")
        continue

    employee_data = pd.DataFrame({
        "Education Level": [education],
        "Job Position": [job_position],
        "Years of Experience": [experience]
    })

    emp_matrix = preprocessor.transform(employee_data)
    emp_pca = pca.transform(emp_matrix)

    full_pred_salary = full_model.predict(emp_matrix)[0]
    pca_pred_salary = pca_model.predict(emp_pca)[0]

    print("\n" + "=" * 55)
    print("              PREDICTION RESULT")
    print("=" * 55)
    print("Education Level      :", education)
    print("Job Position         :", job_position)
    print("Years of Experience  :", experience)
    print("-" * 55)
    print(f"Full Model Salary    : {full_pred_salary:,.2f}")
    print(f"PCA Model Salary     : {pca_pred_salary:,.2f}")
    print("=" * 55)

    again = input("\nWould you like to predict another employee? (Y/N): ").strip().upper()
    if again != "Y":
        print("\nThank you for using the Employee Salary Prediction System!")
        break