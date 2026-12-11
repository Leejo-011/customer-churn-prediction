from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV, cross_validate, cross_val_predict
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score, roc_curve, confusion_matrix
from imblearn.over_sampling import SMOTE
import pandas as pd
import joblib, os

class ModelSelection():
    def __init__(self):
        pass

    def model_eval(self, model_dic, preprocessor, x, y, fe):
        x_train, x_test, y_train, y_test= fe.perform_test_split(x,y)

        rows = []

        for i in range(len(list(model_dic))):
            
            model = list(model_dic.values())[i]

            model_pipeline = Pipeline(steps=[
                ("Preprocessor", preprocessor),
                ("model", model),
            ])

            model_pipeline.fit(x_train, y_train)

            y_pred = model_pipeline.predict(x_test)
            y_pred_prob = model_pipeline.predict_proba(x_test)[:,1]

            rows.append({
                "Model": list(model_dic.keys())[i],
                "Accuracy": round(accuracy_score(y_test, y_pred),4),
                "Precision Score": round(precision_score(y_test, y_pred),4),
                "Recall Score": round(recall_score(y_test, y_pred),4),
                "F1 Score": round(f1_score(y_test, y_pred),4),
                "ROC AUC Score": round(roc_auc_score(y_test, y_pred_prob),4),
                })
           
            print("\nModel: ", list(model_dic.keys())[i])
            print("Confusion Matrix", confusion_matrix(y_test, y_pred))
        
        metrics = pd.DataFrame(rows)
        print(metrics)

    def model_eval_stratifiedkfold(self, model_dic, preprocessor, x, y, fe, score_detail):
        x_train, x_test, y_train, y_test= fe.perform_test_split(x,y)

        score_rows = []

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for model_name, models in model_dic.items():

            model = models
            
            model_pipeline = Pipeline(steps=[
                            ("Preprocessor", preprocessor),
                            ("model", model),
                        ])
            cv = cross_validate(estimator=model_pipeline, scoring=score_detail, X=x_train, y=y_train, cv=skf, n_jobs=-1)

            scores= {}
            scores["Model"] =model_name
            for metric, score_name in score_detail.items():
                val = cv[f"test_{metric}"]
                scores[f"{score_name} mean"]= val.mean()
                scores[f"{score_name} Std"]= val.std()

            score_rows.append(scores)

        validation_df= pd.DataFrame(score_rows)
        print(validation_df.round(3))

    def model_eval_SMOTE(self, model_dic, preprocessor, x, y, fe, score_detail):
        x_train, x_test, y_train, y_test= fe.perform_test_split(x,y)
        
        score_rows = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for model_name, models in model_dic.items():
        
            model = models
            model_pipeline = ImbPipeline(steps=[
                    ("Preprocessor", preprocessor),
                    ("SMOTE", SMOTE(random_state=42)),
                    ("model", model),
                    ])
            cv = cross_validate(estimator=model_pipeline, scoring=score_detail, X=x_train, y=y_train, cv=skf, n_jobs=-1)
        
            scores= {}
            scores["Model"] =model_name
            for metric, score_name in score_detail.items():
                val = cv[f"test_{metric}"]
                scores[f"{score_name} mean"]= val.mean()
                scores[f"{score_name} Std"]= val.std()
        
            score_rows.append(scores)
        
        validation_df= pd.DataFrame(score_rows)
        print(validation_df.round(3))

    def model_eval_GrindCV(self, model_dic, param_dic, preprocessor, x_train, y_train, score_detail, Parent_path):

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        result_row=[]
        best_pipeline = {}
        best_params = {}

        for model_names, models  in model_dic.items():
            model = models
            model_name = model_names
            params = param_dic[model_name]

            model_pipeline = Pipeline(steps=[
                ("Preprocessor", preprocessor),
                ("model", model)
            ])

            if model_name in ["LogisticRegression", "DecisionTreeClassifier"]:
                search_cv = GridSearchCV(estimator=model_pipeline,
                                             param_grid=params,
                                             scoring=score_detail,
                                             refit="f1",
                                             cv = cv,
                                             n_jobs=2,
                                             verbose=1)
            else:
                search_cv = RandomizedSearchCV(
                    estimator=model_pipeline,
                    param_distributions=params,
                    scoring=score_detail,
                    refit="f1",
                    cv=cv,
                    random_state=42,
                    n_jobs=2,
                    n_iter=20,
                    verbose=1
                )

            search_cv.fit(x_train, y_train)
            best_pipeline[model_name] = search_cv.best_estimator_
            idx= search_cv.best_index_

            best_params[model_name] = search_cv.best_params_
            result_row.append({
                "Model": model_name,
                "Accuracy": search_cv.cv_results_["mean_test_accuracy"][idx],
                "Precision": search_cv.cv_results_["mean_test_precision"][idx],
                "Recall" : search_cv.cv_results_["mean_test_recall"][idx], 
                "F1_Mean" : search_cv.cv_results_["mean_test_f1"][idx],
                "F1_Std" : search_cv.cv_results_["std_test_f1"][idx],
                "ROC AUC" : search_cv.cv_results_["mean_test_roc_auc"][idx],
            })

        artifacts_dir = Parent_path / "artifacts"
        os.makedirs(artifacts_dir, exist_ok=True)

        save_path_pipeline = artifacts_dir / "best_churn_pipelines.joblib"
        save_path_estimator = artifacts_dir / "best_churn_estimator.joblib"
        joblib.dump(best_pipeline, save_path_estimator)
        joblib.dump(best_params, save_path_pipeline)
        
        model_eval_df = pd.DataFrame(result_row).sort_values(by="F1_Mean", ascending= False)
        print(model_eval_df.round(3))
        print(f"Best Params: \n", best_pipeline)


    def model_eval_OOF(self, model_dict, x_train, y_train):

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
        
        for model_name, model in model_dict.items():
            cv_predict = cross_val_predict(
                estimator=model,
                X=x_train,
                y=y_train,
                cv= skf,
                n_jobs=2,
                verbose=1,
                method="predict_proba"
            )

            prob = cv_predict[:,1]
            threshold_metrics = []
            
            for th in thresholds:
                y_pred = (prob >= th).astype(int)

                threshold_metrics.append({
                    "Model": model_name,
                    "Threshold": th,
                    "Accuracy": accuracy_score(y_train, y_pred),
                    "Precision": precision_score(y_train, y_pred),
                    "Recall" : recall_score(y_train, y_pred),
                    "F1 Score" : f1_score(y_train, y_pred),
                    "ROC AUC" : roc_auc_score(y_train, prob)
                })
            threshold_metrics_df = pd.DataFrame(threshold_metrics).sort_values(by="F1 Score", ascending=False)
            print(threshold_metrics_df.round(3))


            
