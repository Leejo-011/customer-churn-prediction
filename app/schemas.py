from typing import Literal
from pydantic import BaseModel, Field, field_validator

class NormalisedCustomerInput(BaseModel):
    gender: Literal["Male", "Female"] = Field(..., description="Customer Gender")
    SeniorCitizen: int = Field(..., ge=0, le=1, description= "SeniorCitizen (0/1)")
    Partner: Literal["Yes", "No"] = Field(..., description= "Partner: Yes/No")
    Dependents : Literal["Yes", "No"] = Field(..., description= "Dependents: Yes/No")
    tenure: int = Field(..., ge=0, le=72, description="Tenure in Months")
    PhoneService: Literal["Yes", "No"] = Field(..., description= "PhoneService: Yes/No")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., description= "MultipleLines: Yes/No")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., description = "InternetService: DSL/Fiber optic")
    OnlineSecurity :  Literal["Yes", "No", "No internet service"] = Field(..., description= "OnlineSecurity: Yes/No")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., description= "OnlineBackup: Yes/No")
    DeviceProtection: Literal['Yes', 'No', "No internet service"] = Field(..., description = "DeviceProtection: Yes/No")
    TechSupport: Literal['Yes', 'No', "No internet service"] = Field(..., description = "TechSupport: Yes/No")
    StreamingTV: Literal['Yes', 'No', "No internet service"] = Field(..., description = "StreamingTV: Yes/No")
    StreamingMovies: Literal['Yes', 'No', "No internet service"] = Field(..., description="StreamingMovies: Yes/No")
    Contract: Literal['Month-to-month', 'One year', 'Two year'] = Field(..., description = "Contract: Month-to-month, One year, Two year")
    PaperlessBilling: Literal['Yes', 'No'] = Field(..., description ="PaperlessBilling: Yes/No")
    PaymentMethod: Literal['Electronic check', 'Bank transfer (automatic)', 'Mailed check', 'Credit card (automatic)']= Field(..., description = "PaymentMethod: Electronic check, Bank transfer (automatic), Mailed check, Credit card (automatic)")
    MonthlyCharges: float = Field(..., ge=0.0, description="Monthly charges")
    TotalCharges : float = Field(..., ge=0.0, description="Total Charges for the service")
    
    @field_validator("gender", 
                     "Partner", 
                     "Dependents",
                      "PhoneService",
                      "MultipleLines",
                      "InternetService",
                      "OnlineSecurity",
                      "OnlineBackup",
                      "DeviceProtection",
                      "TechSupport",
                      "StreamingTV",
                      "StreamingMovies",
                      "Contract",
                      "PaperlessBilling",
                      "PaymentMethod", mode="before")
    @classmethod
    def normalise_str(cls, v):
        if isinstance(v, str):
            cleaned = v.strip() 
            lower = cleaned.lower()
            if lower in ["male", "female"]:
                return lower.capitalize()
            if lower in ['yes', 'no']:
                return lower.capitalize()
            if lower == 'fiber optic':
                return "Fiber optic"
            if lower == "dsl":
                return "DSL"
            return cleaned
        return v

    @field_validator("tenure", "SeniorCitizen", mode="before")
    @classmethod
    def normalise_tenure(cls, v):
        if isinstance(v, str):
            cleaned = v.strip()
            return int(cleaned)
        return v


    @field_validator("MonthlyCharges", "TotalCharges", mode="before")
    @classmethod
    def normalise_monthlycharges(cls, v):
        if isinstance(v, str):
            return float(v.strip())
        return v


class ChurnPredictionResponse(BaseModel):
    threshold: float = Field(... , ge=0.0, le=1.0, description= "Classification Threshold")
    churn_probability : float = Field(..., ge=0.000, le= 1.000, description= "Model's Prediction Probability")
    prediction : Literal["Yes", "No"] = Field(..., description= "Final prediction")

    @field_validator("threshold", "churn_probability", mode="before")
    @classmethod
    def normalise_float(cls, v):
        if isinstance(v, str):
            return float(v.strip())
        return v

    @field_validator("prediction", mode="before")
    @classmethod
    def normalise_prediction(cls, v):
        if isinstance(v, str):
            return v.strip().capitalize()
        return v