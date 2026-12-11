import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class FeatureEncoding():

    def __init__(self, data_path, DB_path, Cleaned_data_path):
        self.data_path = data_path
        self.DB_path = DB_path
        self.Cleaned_data_path = Cleaned_data_path

    def segregate_test_train_data(self, df):

        #remove hurcustomerID, as this column detail won't help in model creation
        df= df.drop(columns='hurcustomerID')
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0:"No", 1:"Yes", '0':"No", "1":"Yes"})
        
        x = df.drop(columns='Churn')
        y = df['Churn']

        print("\nTrain Data size: ", x.shape)
        print("Test Data size: ", y.shape)
        print("Training Columns: ", x.columns.to_list())

        return x, y

    def perform_test_split(self, x,y):
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42, stratify=y)
        
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        y_test_encoded = le.transform(y_test)

        return x_train, x_test, y_train_encoded, y_test_encoded


    def check_balance(self, y_train, y_test):

        y_train_count = y_train.value_counts(normalize= True)*100
        y_test_count = y_test.value_counts(normalize= True)*100

        balance_table = pd.DataFrame({"Y_train": y_train_count, "Y_test": y_test_count})

        print("Balance Table: ", balance_table)
