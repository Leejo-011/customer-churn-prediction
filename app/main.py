from fastapi import FastAPI, Request, HTTPException
import pandas as pd
from app.schemas import NormalisedCustomerInput, ChurnPredictionResponse
from contextlib import asynccontextmanager
from app.model_loader import load_predict_model
from src.logger import logger
from pathlib import Path
from fastapi.responses import FileResponse

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Model loading started.")
    model, threshold = load_predict_model()

    app.state.model = model
    app.state.threshold = threshold
    logger.info("Model loaded successfully.")

    yield

app = FastAPI(lifespan= lifespan)

@app.get('/health')
def health_check():
    return {"message" : "Customer Churn Prediction API is running"}

@app.get('/ready')
def readiness_check(request: Request):
    model = getattr(request.app.state, "model", 'None')
    threshold = getattr(request.app.state, "threshold", 'None')

    if model is None or threshold is None:
        raise HTTPException(
            status_code= 503,
            detail = "Model is not ready"
        )
    return {"msg": "Model is ready"}


@app.get('/', include_in_schema=False)
def serve_homepage():
    html_path = Path(__file__).resolve().parent/"index.html"
    return FileResponse(html_path)

@app.post('/predict', response_model= ChurnPredictionResponse)
def predict_churn(customer: NormalisedCustomerInput, request: Request):
    logger.info("Prediction request received")
    try:
        customer_data = pd.DataFrame([customer.model_dump()])

        tenure= customer_data["tenure"].iloc[0]
        customer_data["tenure_bucket"] = get_tenure_bucket(tenure)

        model = request.app.state.model
        threshold = request.app.state.threshold

        y_pred_prob = model.predict_proba(customer_data)[:,1][0]

        prediction = "Yes" if y_pred_prob>=threshold else "No"
        logger.info(
        "Prediction completed successfully. Probability: %.3f, Prediction: %s",
        y_pred_prob, prediction)

    except Exception:
        logger.exception("Unexpected error during churn prediction")

        raise HTTPException(status_code =500, detail="An internal error occurred while generating the prediction.")

    return {
        "threshold": threshold,
        "churn_probability": round(float(y_pred_prob),3),
        "prediction" : prediction,
    }

def get_tenure_bucket(tenure:int)-> str:

    if tenure <= 12:
        tenure_bucket = "0-12 months"
    elif tenure <=24:
        tenure_bucket = "13-24 months"
    elif tenure <=48:
        tenure_bucket = "25-48 months"
    else:
        tenure_bucket = "49-72 months"

    return tenure_bucket

