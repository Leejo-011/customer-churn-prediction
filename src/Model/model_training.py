from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import joblib

class ModelTraining():

    def __init__(self, x_train, x_test, y_train, y_test, preprocessor):
        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test
        self.preprocessor = preprocessor

    def load_saved_model(self, model_path):
        best_pipeline= joblib.load(model_path)

        lr_model = best_pipeline["LogisticRegression"]
        xgb_model = best_pipeline["XGBClassifier"]

        return lr_model, xgb_model


    def model_train(self):
        model = LogisticRegression(max_iter=1000, class_weight="balanced", verbose=1)

        model_pipeline = Pipeline(steps=[
            ("preprocessor", self.preprocessor),
            ("model", model)
        ])

        model_pipeline.fit(self.x_train, self.y_train)

        y_pred = model_pipeline.predict(self.x_test)
        y_pred_prob = model_pipeline.predict_proba(self.x_test)[:,1]

        print("Accuracy Score: ", round(accuracy_score(self.y_test, y_pred),4))
        print("Precision Score", round(precision_score(self.y_test, y_pred),4))
        print("Recall Score", round(recall_score(self.y_test, y_pred),4))
        print("F1 Score", round(f1_score(self.y_test, y_pred),4))
        print("ROC AUC Score", round(roc_auc_score(self.y_test, y_pred_prob),4))

        print("\nConfusion Matrix", confusion_matrix(self.y_test, y_pred))

    def eval_test_prob(self, x_test, y_test, xgb_model, threshold):

        y_predict_prob = xgb_model.predict_proba(x_test)[:,1]
        y_pred = (y_predict_prob >= threshold).astype(int)

        print("XGR Model Test Evaluation")
        print("Accuracy Score: ", round(accuracy_score(y_test, y_pred),4))
        print("Precision Score", round(precision_score(y_test, y_pred),4))
        print("Recall Score", round(recall_score(y_test, y_pred),4))
        print("F1 Score", round(f1_score(y_test, y_pred),4))
        print("ROC AUC Score", round(roc_auc_score(y_test, y_predict_prob),4))
        print("Confusion Matrix", confusion_matrix(y_test, y_pred))
        print("Classification Report", classification_report(y_test, y_pred))

    def save_final_model(self, model, threshold, path):
        final_model = {
            "model" : model,
            "threshold" : threshold
        }

        joblib.dump(final_model, path)

    def load_final_model(self, path):
        final_model = joblib.load(path)

        return final_model['model'], final_model['threshold']







