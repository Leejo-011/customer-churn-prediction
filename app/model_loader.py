import joblib
from pathlib import Path

parent = Path(__file__).resolve().parents[1]
model_path = parent/"artifacts"/"final_churn_estimator.joblib"

def load_predict_model():
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at: {model_path}"
        )
    
    model_dic = joblib.load(model_path)

    if not isinstance(model_dic, dict):
        raise ValueError(f"Expected loaded artifact to be a dict, got {type(model_dic).__name__}.")
    
    missing_key = [key for key in ("model", "threshold") if key not in model_dic]
    if missing_key:
        raise ValueError(f"Missing required keys in model artifact: {missing_key}")

    model = model_dic['model']
    threshold = model_dic['threshold']

    if not callable(getattr(model, 'predict_proba', None)):
        raise ValueError("Loaded model does not support predict_proba().")

    if not isinstance(threshold, (float, int)) or isinstance(threshold, bool):
        raise ValueError(f"Threshold value should be a number")
    if not 0 <= threshold <= 1:
        raise ValueError(f"Threshold value should be within 0 and 1, received threshold value: {threshold}")

    return model, threshold