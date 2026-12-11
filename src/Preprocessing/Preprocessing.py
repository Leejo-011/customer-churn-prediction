from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer

class PreProcecssing():

    def __init__(self):
        pass

    def identify_columntypes(self, df):
            numerical_colm = df.select_dtypes(include="number").columns.to_list()
            categorical_colm = df.select_dtypes(exclude="number").columns.to_list()
    
            print("\nNumerical Column", numerical_colm)
            print("\nCategorical Column", categorical_colm)
    
            return numerical_colm, categorical_colm

    def feature_engineering(self, x_train, x_test, y_train, y_test):
    
            numerical_colm, categorical_columns = self.identify_columntypes(x_train)
    
            num_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="mean")),
                ("standarisation", StandardScaler())
            ])
    
            cat_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoding", OneHotEncoder(handle_unknown="ignore"))
            ])
    
            preprocessor = ColumnTransformer(transformers=[
                ("numerical", num_pipeline, numerical_colm),
                ("categorical", cat_pipeline, categorical_columns)
            ])
    
            x_train_processed = preprocessor.fit_transform(x_train)
            x_test_processed = preprocessor.transform(x_test)
            
            print("\nProcessed X_train shape", x_train_processed.shape)
            print("Y_train shape", y_train.shape)
            
            print("\nProcessed X_test shape", x_test_processed.shape)
            print("Y_test shape", y_test.shape)
    
    
            return preprocessor