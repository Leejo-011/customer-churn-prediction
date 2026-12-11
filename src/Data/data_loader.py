import pandas as pd

class DataLoader():

    def __init__(self, Cleaned_data_path):
        self.cleander_data_path = Cleaned_data_path

    def load_data(self):
        if self.cleander_data_path.exists():
            df = pd.read_csv(self.cleander_data_path)
        else:
            raise ValueError(f"Provided {self.cleander_data_path} doesn't exist, please check...")

        print("Dataset Shape: ", df.shape)
        print(df.head(5))
        return df