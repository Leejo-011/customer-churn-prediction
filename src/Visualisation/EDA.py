import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from pathlib import Path
from SQL_exploration import SQLExploration
#Define Project Paths

class EDA(SQLExploration):

    def __init__(self, data_path, DB_path, Cleaned_data_path):
        super().__init__(data_path, DB_path)
        self.Cleaned_data_path = Cleaned_data_path

    #Load Dataset
    def load_dataset(self):
        """Load the original CSV and check basic dimensions."""

        if not self.Data_path.exists():
            raise ValueError(
                f"Dataset not found at {self.Data_path}, please check the file location and filename"
            )

        df = pd.read_csv(self.Data_path)

        print("\n========== DATASET OVERVIEW ==========")
        print("Rows: ", df.shape[0])
        print("Columns: ", df.shape[1])

        print("Original Data Types: ", df.dtypes.to_string())

        return df

    #Missing Value
    def check_missing_values(self, df):
        """Display missing values before cleaning."""

        print("\n========== MISSING VALUES BEFORE CLEANING ==========")
        missing_count = df.isnull().sum()
        missing_count = missing_count[missing_count>0]

        if missing_count.empty:
            print("No missing values observed..!")
        else:
            print("Missing Count: ", missing_count.to_string())

        print("\nNumber of Missing Cell", df.isnull().sum().sum())


    #Duplicate Records
    def check_duplicate_records(self, df):

        print("\n========== DUPLICATE CHECK ==========")

        duplicated_rows = df.duplicated().sum()
        duplicate_customer_id = (df['hurcustomerID'].duplicated().sum())

        print("Duplicated Rows: ", {duplicated_rows})
        print("Duplicated Customer IDs: ", duplicate_customer_id)

    #TotalCharges
    def clean_total_charges(self, df):
        print("\n========== TOTALCHARGES CLEANING ==========")

        blank_total_charges = df['TotalCharges'].astype(str).str.strip().eq("").sum()

        print("Total Blank Charges: ", blank_total_charges)

        df['TotalCharges'] = df['TotalCharges'].astype(str).str.strip()
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

        print("Datatype of TotalCharges after conversion: ", df['TotalCharges'].dtype)
        print("No. of Missing values in TotalCharges: ", df['TotalCharges'].isnull().sum())

        missing_charge_rows = df[df["TotalCharges"].isnull()]
        print("Rows with missing TotalCharges and tenure == 0: ", (missing_charge_rows["tenure"]==0).sum())

        return df

    def check_class_balance(self, df):

        print("\n========== TARGET CLASS BALANCE ==========")

        churn_count = df['Churn'].value_counts()
        churn_percentage = df['Churn'].value_counts(normalize=True)*100

        balance_table = pd.DataFrame({"Customer_count": churn_count, "Percentage": churn_percentage})

        print("Overall CHurn Rate: ", round(balance_table.loc["Yes", "Percentage"], 2), "%")

    def calculate_churn_rate(self, df, column):
        """Calculate churn rate for each category of a feature."""

        summary = (df.groupby(column, dropna=False)
                .agg(customers = ("Churn", "size"),
                        Churned_customers = ("Churn",
                                            lambda values: (values == "Yes").sum()
                                            )
                        ).reset_index()
                )
        summary["Churn_rate_perc"] = ((summary["Churned_customers"]/summary["customers"])*100).round(2)

        return summary

    def create_tenure_buckets(self, df):
        """Group tenure into practical business segments."""

        df["tenure_bucket"] = pd.cut(
            df["tenure"], bins=[-1, 12, 24, 48, 72], labels= ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
        )

        return df

    def plot_churn_rate(self,
        summary,
        category_column,
        title,
        filename
    ):
        """Create and save a churn rate bar chart."""
        plt.figure(figsize=(10,6))

        sns.barplot(data = summary, x=category_column, y="Churn_rate_perc")

        plt.title(title)
        plt.xlabel(category_column)
        plt.ylabel("Churn Rate pct")

        plt.xticks(rotation= 25, ha="right")
        plt.tight_layout()

        output_path = self.Processed_path/filename

        plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()
        print("Plot Image path: ", output_path)


    def generate_eda_plots(self, df):
        """Generate churn plots for important features."""

        print("\n========== GENERATING EDA PLOTS ==========")

        self.Processed_path.mkdir(parents=True, exist_ok=True)

        # Churn by contract
        contract_summary = self.calculate_churn_rate(df, "Contract")

        print("\nChurn by contract:")
        print(contract_summary.to_string(index=False))

        self.plot_churn_rate(
            contract_summary,
            "Contract",
            "Churn Rate by Contract Type",
            "churn_by_contract.png"
        )

        #Churn by Tenure
        tenure_summary = self.calculate_churn_rate(df, "tenure")

        print("\nChurn by Tenure")
        print(tenure_summary.to_string(index=False))

        self.plot_churn_rate(tenure_summary, "tenure", "Churn Rate by Tenure", "churn_by_Tenure.png")

        #Churn by PaymentMethod
        payment_summary = self.calculate_churn_rate(df, "PaymentMethod")

        print("\nChurn by PaymentMethod")
        print(payment_summary.to_string(index=False))

        self.plot_churn_rate(payment_summary, "PaymentMethod", "Churn Rate by PaymentMethod", "churn_by_PaymentMethod.png")

        #Churn by Internet Service
        InternetService_Summary = self.calculate_churn_rate(df, "InternetService")

        print("\n Churn by InternetService")
        print(InternetService_Summary.to_string(index=False))

        self.plot_churn_rate(InternetService_Summary, "InternetService", "Churn Rate by InternetService", "churn_by_InternetService.png")


    def save_cleaned_dataset(self,df):

        self.Processed_path.mkdir(parents=True, exist_ok=True)

        df.to_csv(self.Cleaned_data_path, index=False)

        print("\n=============Cleaned Dataset==============")
        print(f"Saved to: {self.Cleaned_data_path}")
        print("No. of Rows: ", df.shape[0])
        print("No. of Columns: ", df.shape[1])

    def main(self):
        df = self.load_dataset()

        self.check_missing_values(df)
        self.check_duplicate_records(df)
        
        self.clean_total_charges(df)
        self.check_class_balance(df)

        df= self.create_tenure_buckets(df)

        self.generate_eda_plots(df)

        self.save_cleaned_dataset(df)