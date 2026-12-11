from app.main import app, get_tenure_bucket
from fastapi.testclient import TestClient
from unittest.mock import patch

valid_customer_data = {
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 10,
  "PhoneService": "No",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "Yes",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "One year",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 40.50,
  "TotalCharges": 450.62,
}

def test_health_check():

    with TestClient(app) as client:
        response = client.get('/health')

    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "running" in data["message"].lower()

def test_predict_valid_customer_data():

    with TestClient(app) as client:
        response = client.post('/predict', json=valid_customer_data)

    assert response.status_code == 200
    data = response.json()

    assert "threshold" in data
    assert "churn_probability" in data
    assert "prediction" in data

    assert 0.0 <= data["churn_probability"] <=1
    assert isinstance(data["threshold"], float)
    assert data["prediction"] in {'Yes', 'No'}

def test_predict_invalid_customer_data():
    invalid_customer_data = {**valid_customer_data, "tenure":-1}

    with TestClient(app) as client:
        response = client.post('/predict', json= invalid_customer_data)

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data

def test_missing_customer_data():
    missing_customer_data = {
        k:v for k, v in valid_customer_data.items() if k != "TechSupport"
    }

    with TestClient(app) as client:
        response = client.post('/predict', json=missing_customer_data)

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data

def test_prediction_check():
    with TestClient(app) as client:
        response = client.post('/predict', json= valid_customer_data)

    assert response.status_code == 200
    data = response.json()

    threshold= data["threshold"]
    churn_Prob = data["churn_probability"]
    Predict = data["prediction"]

    print(f"\nprob={churn_Prob}, threshold={threshold}, prediction={Predict}")
    if churn_Prob >= threshold:
        assert Predict == "Yes"
    else:
        assert Predict == "No"

def test_tenure():
    assert get_tenure_bucket(8) == "0-12 months"
    assert get_tenure_bucket(14) == "13-24 months"
    assert get_tenure_bucket(25) == "25-48 months"
    assert get_tenure_bucket(49) == "49-72 months"
    assert get_tenure_bucket(72) == "49-72 months"

def test_prediction_server_error():
    with TestClient(app) as client:
        with patch.object(
            app.state.model, "predict_proba", side_effect = Exception("Simulated prediction failure")):
            
            response = client.post('/predict', json=valid_customer_data)

        assert response.status_code == 500

        data = response.json()
        assert "detail" in data
        assert "Simulated prediction failure" not in data["detail"]

def test_invalid_categories():
    missing_category_data = {**valid_customer_data, "InternetService" : "Satellite"}

    with TestClient(app) as client:
        response = client.post('/predict')

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data            
