import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score, accuracy_score, roc_auc_score

from Data.data_loader import DataLoader
from Feature_Engineering.Feature_Engineering import FeatureEncoding
from Preprocessing.Preprocessing import PreProcecssing
from Model.model_selection import ModelSelection
from Model.model_training import ModelTraining
from logger import logging
from Model.model_predict import PredictData

if __name__ == "__main__":
    
    #set the path
    Parent_path = Path(__file__).resolve().parents[1]
    
    Data_Path = (Parent_path/'Data'/'Raw'/'WA_Fn-UseC_-Telco-Customer-Churn.csv')
    DB_Path = (Parent_path/'Data'/'Processed'/"telco_churn.db")
    Cleaned_data_path = (Parent_path/'Data'/'Processed'/'telco_churn_clean.csv')
    
    #Load data into SQLite
    sqle = SQLExploration(Data_Path, DB_Path)
    logging.info("Initiating Data into SQL DB")
    df = sqle.fetch_data()
    sqle.load_data_into_sqlite(df)
    sqle.run_queries(DB_Path)
    logging.info("Loaded Data into SQL DB successfully")

    logging.info("Initiating Data Loader")
    dl = DataLoader(Cleaned_data_path)
    df = dl.load_data()
    logging.info("Data Loading Completed")

    #Feature Encoding
    fe = FeatureEncoding(Data_Path, DB_Path, Cleaned_data_path)
    pre = PreProcecssing()
    logging.info("Initiating Feature Encoding")
    x,y = fe.segregate_test_train_data(df)
    x_train, x_test, y_train, y_test= fe.perform_test_split(x,y)

    preprocessor = pre.feature_engineering(x_train, x_test, y_train, y_test)
    logging.info("Feature Encoding completed successfully")

    ms = ModelSelection()
    #check suitable models
    model_list = {
        "LogisticRegression" : LogisticRegression(),
        "DecisionTreeClassifier" : DecisionTreeClassifier(),
        "RandomForestClassifier" : RandomForestClassifier(random_state=42, n_jobs=1),
        "XGBClassifier" : XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
        "CatBoostClassifier" : CatBoostClassifier(loss_function="Logloss", random_seed=42)
    }

    model_params = {
        "LogisticRegression" : {
            "model__C" : [0.01, 0.1, 1, 10, 100],
            "model__solver" : ['liblinear', 'lbfgs'],
            "model__class_weight" : [None, 'balanced'],
            "model__max_iter" : [1000],
            "model__random_state" : [42] 
        },

        "DecisionTreeClassifier" : {
            "model__random_state" : [42],
            "model__criterion" : ['gini', 'entropy', 'log_loss'],
            "model__max_depth" : [3, 5, 10, 15, None],
            "model__min_samples_split" : [2, 5, 10, 20],
            "model__min_samples_leaf" : [1, 2, 5, 10],
            "model__class_weight" : [None, 'balanced']
        },

        "RandomForestClassifier" : {
            "model__n_estimators" : [100, 200, 300],
            "model__max_depth" : [5, 10, 20, None],
            "model__min_samples_split": [2,5,10],
            "model__min_samples_leaf" : [1,2,4],
            "model__max_features" : ['sqrt', 'log2'],
            "model__class_weight" : [None, 'balanced', 'balanced_subsample']
        },

        "XGBClassifier" : {
            "model__n_estimators" : [100, 200, 300],
            "model__max_depth" : [3,4,5,7],
            "model__learning_rate" : [0.01, 0.05, 0.1, 0.2],
            "model__subsample" : [0.7, 0.8, 1.0],
            "model__colsample_bytree" : [0.7, 0.8, 1.0],
            "model__min_child_weight" : [1,3,5],
            "model__scale_pos_weight" : [1,2,3]
        },

        "CatBoostClassifier" : {
            "model__iterations" : [100,200,300],
            "model__depth" : [4,6,8],
            "model__learning_rate" : [0.01, 0.05, 0.1],
            "model__l2_leaf_reg" : [1, 3, 5, 7],
            "model__auto_class_weights" : [None, 'Balanced'],
            "model__random_strength" : [0,1,2]
        }
    }

    pos_label = "Yes" if pd.Series(y_train).isin(["No", "Yes"]).any() else 1
    scoring = {
                    "accuracy": "accuracy",
                    "precision" : make_scorer(precision_score, pos_label = pos_label),
                    "recall" : make_scorer(recall_score, pos_label=pos_label, zero_division=0),
                    "f1" : make_scorer(f1_score, zero_division=0, pos_label=pos_label),
                    "roc_auc": "roc_auc",
                }
    
    ms.model_eval(model_dic=model_list, preprocessor=preprocessor, x=x, y=y, fe=fe)
    ms.model_eval_stratifiedkfold(model_dic=model_list, preprocessor=preprocessor, x=x, y=y, fe=fe, score_detail=scoring)
    ms.model_eval_SMOTE(model_dic=model_list, preprocessor=preprocessor, x=x, y=y, fe=fe, score_detail=scoring)
    ms.model_eval_GrindCV(model_list, model_params, preprocessor, x_train, y_train, scoring, Parent_path)
    
    model_param = Parent_path/ "artifacts"/"best_churn_pipelines.joblib"
    model_path = Parent_path/ "artifacts"/"best_churn_estimator.joblib"

    mt = ModelTraining(x_train, x_test, y_train, y_test, preprocessor)
    lr_model, xgb_model = mt.load_saved_model(model_path)
    selected_model = {
        "LogisticRegression" : lr_model,
        "XGBClassifier" : xgb_model
    }
    #ms.model_eval_OOF(selected_model, x_train, y_train)
    
    #train the best model
    final_model_path = Parent_path/ "artifacts"/"final_churn_estimator.joblib"
    mt.model_train()
    mt.eval_test_prob(x_test, y_test, xgb_model, 0.45)
    mt.save_final_model(xgb_model, 0.45, path=final_model_path)
    mt.load_final_model(final_model_path)

"""
if __name__ == "__main__":
    Parent_path = Path(__file__).resolve().parents[1]
    final_model_path = Parent_path/ "artifacts"/"final_churn_estimator.joblib"
    pd= PredictData()
    df = pd.enter_customer_data()
    pd.predict_output(df, final_model_path)
"""

