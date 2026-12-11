# Customer Churn Prediction

A machine learning project that predicts whether a telecommunications customer is likely to leave a service provider. The project covers the end-to-end machine learning workflow, from data exploration and preprocessing to model evaluation, threshold tuning, and deployment through a FastAPI application and Docker.

## 1. Project Overview

Customer churn is an important business problem for telecommunications companies. Identifying customers who are likely to leave allows businesses to prioritize customer retention efforts.

The objective of this project is to build a binary classification model that predicts customer churn using customer demographics, subscribed services, account information, and billing details.

The final application accepts customer information through an HTML form or REST API and returns:

- Predicted churn status (`Yes` or `No`).
- Estimated churn probability.
- Classification threshold used for the prediction.

## 2. Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** IBM Telco Customer Churn dataset, available through Kaggle.

Dataset characteristics:

- 7,043 customer records.
- 21 original columns.
- Target variable: `Churn`.
- Binary classification problem.

The target distribution is approximately:

- 73.5% customers did not churn.
- 26.5% customers churned.

The dataset contains information about customer demographics, tenure, services, contracts, payment methods, and charges.

**Note:** The raw and processed datasets are excluded from this Git repository. Download the dataset and place the original CSV file in the `Data/Raw/` directory before running the data exploration and training workflow.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data manipulation | Pandas, NumPy |
| Data visualization | Matplotlib, Seaborn |
| Database and SQL | SQLite |
| Machine learning | Scikit-learn |
| Additional ML libraries | XGBoost, CatBoost, Imbalanced-learn |
| API development | FastAPI, Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Model persistence | Joblib |
| Testing | Pytest, HTTPX |
| Containerization | Docker |

## 4. Project Workflow

### Step 1: Data Exploration using SQL

- Loaded the original dataset into SQLite.
- Performed SQL-based exploration using business-oriented queries.
- Examined customer distribution, contract types, payment methods, and churn patterns.

### Step 2: Data Cleaning and Exploratory Data Analysis

- Converted `TotalCharges` into a numeric column.
- Investigated 11 missing `TotalCharges` values, which corresponded to customers with zero tenure.
- Examined churn patterns across contract types, tenure, payment methods, and internet services.
- Created a tenure bucket feature for customer segmentation.

### Step 3: Feature Engineering and Preprocessing

- Removed the customer ID column because it does not provide useful predictive information.
- Converted `SeniorCitizen` into a categorical feature.
- Separated input features and the target variable.
- Used a stratified train-test split with an 80:20 ratio.
- Applied numerical preprocessing using mean imputation and StandardScaler.
- Applied categorical preprocessing using most-frequent imputation and OneHotEncoder.
- Combined preprocessing steps using Scikit-learn's ColumnTransformer.

### Step 4: Model Training and Comparison

Started with baseline models:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest

Because the dataset contains fewer churn customers than non-churn customers, class imbalance was investigated using:

- Class weighting.
- SMOTE oversampling.

Additional models were evaluated:

- XGBoost
- CatBoost

A stratified five-fold cross-validation strategy was used to compare model performance.

### Step 5: Hyperparameter Tuning

Hyperparameters were tuned using:

- GridSearchCV for selected models.
- RandomizedSearchCV for computationally larger search spaces.

The F1-score was used as the primary tuning metric to balance precision and recall.

XGBoost achieved the strongest cross-validation F1-score among the tuned models.

### Step 6: Classification Threshold Tuning

The default classification threshold of 0.50 was not treated as mandatory.

Out-of-fold prediction probabilities were generated for Logistic Regression and XGBoost to examine the effect of different thresholds.

The final XGBoost threshold was set to **0.45** to prioritize recall and identify more potential churn customers, accepting additional false-positive predictions.

### Step 7: Final Model Evaluation

The selected model was evaluated on the held-out test dataset.

### Step 8: Model Saving

The final trained model is saved using Joblib.

The saved artifact contains:

- The fitted preprocessing and prediction pipeline.
- The selected classification threshold (0.45).

The preprocessing pipeline is included with the model, so new customer data receives the same transformations used during training.

### Step 9: API Development and Deployment

Built a FastAPI application that:

- Loads the trained model during application startup.
- Validates incoming customer information using Pydantic.
- Derives the tenure bucket internally.
- Generates churn probabilities.
- Applies the selected classification threshold.
- Returns a structured JSON response.

An HTML, CSS, and JavaScript frontend provides a simple customer input form.

The application is containerized using Docker.

## 5. Model Performance

### Cross-validation results after hyperparameter tuning

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.788 | 0.583 | 0.711 | **0.640** | 0.846 |
| Random Forest | 0.778 | 0.564 | 0.721 | 0.632 | 0.845 |
| CatBoost | 0.761 | 0.535 | 0.772 | 0.632 | 0.844 |
| Logistic Regression | 0.754 | 0.525 | 0.792 | 0.631 | 0.846 |
| Decision Tree | 0.746 | 0.516 | 0.776 | 0.619 | 0.815 |

### Final test performance

**Selected model:** XGBoost

**Classification threshold:** 0.45

| Metric | Test score |
|---|---:|
| Accuracy | 0.7594 |
| Precision | 0.5333 |
| Recall | 0.7487 |
| F1-score | 0.6229 |
| ROC-AUC | 0.8379 |

### Confusion Matrix

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 790 | 245 |
| Actual Churn | 94 | 280 |

The model identifies approximately 74.9% of actual churn customers in the held-out test dataset.

The selected threshold prioritizes identifying potential churn customers rather than maximizing overall accuracy.

**Evaluation note:** Hyperparameters were selected using the training data before generating out-of-fold predictions for threshold selection. This means the threshold-selection estimates are not completely independent of hyperparameter selection and may be somewhat optimistic. Nested cross-validation would provide a more rigorous estimate.

## 6. Project Structure

```text
Customer Churn Prediction/
│
├── app/
│   ├── __init__.py
│   ├── index.html
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
│
├── artifacts/
│   └── final_churn_estimator.joblib
│
├── Data/
│   ├── Raw/
│   └── Processed/
│
├── src/
│   ├── Data/
│   │   └── data_loader.py
│   │
│   ├── Feature_Engineering/
│   │   └── Feature_Engineering.py
│   │
│   ├── Model/
│   │   ├── model_predict.py
│   │   ├── model_selection.py
│   │   └── model_training.py
│   │
│   ├── Preprocessing/
│   │   └── Preprocessing.py
│   │
│   ├── SQL_Exploration/
│   │   └── SQL_exploration.py
│   │
│   ├── Visualisation/
│   │   └── EDA.py
│   │
│   ├── logger.py
│   └── main.py
│
├── tests/
│   └── test_api.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
├── root.py
└── README.md
```

## 7. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Docker Desktop (optional, for containerized execution)

### Clone the repository

```bash
git clone <https://github.com/Leejo-011/customer-churn-prediction.git>
cd "Customer Churn Prediction"
```

### Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the FastAPI application

From the project root:

```bash
uvicorn app.main:app --reload
```

Open the following URLs:

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8000/` | HTML prediction interface |
| `http://127.0.0.1:8000/health` | Application health check |
| `http://127.0.0.1:8000/ready` | Model readiness check |
| `http://127.0.0.1:8000/docs` | Interactive API documentation |

## 8. API Usage

### Prediction endpoint

**Method:** POST

**Endpoint:**

```text
/predict
```

The API accepts customer information as JSON.

Example request:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 1026.0
}
```

Example response:

```json
{
  "threshold": 0.45,
  "churn_probability": 0.482,
  "prediction": "Yes"
}
```

The probability and prediction above illustrate the response format.

## 9. Docker Deployment

### Build the Docker image

```bash
docker build -t churn-prediction-api .
```

### Run the container

```bash
docker run -d --name churn-api --restart unless-stopped -p 8000:8000 churn-prediction-api
```

### Check the running container

```bash
docker ps
```

Open:

```text
http://localhost:8000/
```

To view container logs:

```bash
docker logs churn-api
```

## 10. Running Tests

Run the automated API tests from the project root:

```bash
pytest -v
```

The test suite covers:

- Health check.
- Valid prediction requests.
- Invalid customer inputs.
- Missing required fields.
- Invalid categorical values.
- Prediction consistency with the classification threshold.
- Tenure bucket boundaries.
- Prediction error handling.

**Current test result:** 8 tests passed.

## 11. Limitations and Future Improvements

Potential improvements include:

- Use nested cross-validation for more rigorous model and threshold selection.
- Investigate SMOTENC for oversampling mixed categorical and numerical data.
- Perform additional feature engineering and feature importance analysis.
- Add model explainability using SHAP.
- Add model monitoring and prediction logging.
- Deploy the API to a cloud hosting platform.
- Evaluate business impact using customer retention costs and expected customer value.
- Add automated CI/CD testing and deployment.

## 12. Author

Developed as an end-to-end machine learning portfolio project, demonstrating data analysis, feature engineering, model selection, classification threshold tuning, API development, testing, and Docker-based deployment.

## 13. Live Application & Screenshots

URL: https://customer-churn-prediction-akoh.onrender.com
