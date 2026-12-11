from Model.model_training import ModelTraining
import pandas as pd
import joblib

class PredictData():

    def __init__(self):
        pass

    @staticmethod
    def _prompt_int(prompt):
        try:
            return int(input(prompt).strip())
        except ValueError:
            print("Invalid input. Enter a whole number.")

    @staticmethod
    def _prompt_float(prompt):
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Invalid input. Enter a numeric value.")

    def enter_customer_data(self):
        tenure = self._prompt_int("Tenure: No. of Months")
        MonthlyCharges = self._prompt_float("MonthlyCharges")

        senior_raw = input("SeniorCitizen (yes/no) or (0/1): ").strip().lower()
        SeniorCitizen = 1 if senior_raw in ["yes", "1"] else 0

        input_data = {
            'gender': input("Gender: Male/Female").strip().capitalize(),
            'SeniorCitizen': SeniorCitizen,
            'Partner': input("Partner: Yes/No").strip().capitalize(),
            'Dependents' : input("Dependents: Yes/No").strip().capitalize(),
            'tenure': tenure,
            'PhoneService': input("PhoneService: Yes/No").strip().capitalize(),
            'MultipleLines': input("MultipleLines: Yes/No").strip().capitalize(),
            'InternetService': input("InternetService: DSL/Fiber optic").strip(),
            'OnlineSecurity':input("OnlineSecurity: Yes/No").strip().capitalize(),
            'OnlineBackup': input("OnlineBackup: Yes/No").strip().capitalize(),
            'DeviceProtection': input("DeviceProtection: Yes/No").strip().capitalize(),
            'TechSupport': input("TechSupport: Yes/No").strip().capitalize(),
            'StreamingTV': input("StreamingTV: Yes/No").strip().capitalize(),
            'StreamingMovies': input("StreamingMovies: Yes/No").strip().capitalize(),
            'Contract': input("Contract: Month-to-month, One year, Two year").strip(),
            'PaperlessBilling': input("PaperlessBilling: Yes/No").strip().capitalize(),
            'PaymentMethod': input("PaymentMethod: Electronic check, Bank transfer (automatic), Mailed check, Credit card (automatic)").strip(),
            'MonthlyCharges': MonthlyCharges,
            'tenure_bucket': input("tenure_bucket: 0-12 months, 13-24 months, 25-48 months, 49-72 months").strip()
        }
        input_data['TotalCharges']= round(tenure * MonthlyCharges, 2)

        return pd.DataFrame([input_data])

    def predict_output(self, df, model_path):
        model_dic = joblib.load(model_path)
        model = model_dic["model"]
        threshold = model_dic["threshold"]

        y_pred_prob = model.predict_proba(df)[:,1]

        print("Prediction Prob: ", y_pred_prob)
        if y_pred_prob >= threshold:
            print("The customer will Churn") 
        else:
            print("The customer will not Churn")