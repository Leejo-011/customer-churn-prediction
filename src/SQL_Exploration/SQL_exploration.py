from pathlib import Path
import sqlite3
import pandas as pd

#Path
class SQLExploration():
     def __init__(self, data_path, DB_path):
        self.Data_path = data_path
        self.DB_path = DB_path

     def fetch_data(self):
          """Read the original CSV and perform basic validation."""

          if not self.Data_Path.exists():
               raise FileNotFoundError(
                    f"Dataset not found: {self.Data_Path}\n"
                    "Please place the CSV inside data/raw/."
                    )

          df = pd.read_csv(self.Data_Path)

          print("Number of rows: ", df.shape[0])
          print("Number of columns: ", df.shape[1])

          print("Column names: ", df.columns.tolist())

          if 'Churn' not in df.columns:
               raise ValueError("The dataset does not contain the Churn column.")
          if df['Churn'].isna().any():
               raise ValueError("The Churn column contains missing values.")

          print("First 5 rows: \n", df.head().to_string(index=False))

          return df

     def load_data_into_sqlite(self,df):

          self.DB_Path.parent.mkdir(parents=True, exist_ok=True)

          with sqlite3.connect(self.DB_Path) as connection:

               df.to_sql("Customer", connection, if_exists='replace', index = False)

               row_count = pd.read_sql_query("Select count(*) as total_rows from Customer", connection)

               print("\n========== SQLITE DATABASE ==========")
               print(f"Database created at: {self.DB_Path}")
               print(f"Rows loaded: {row_count.iloc[0,0]}")

     def run_queries(self, DB_Path):

          print("\n========== BUSINESS SQL ANALYSIS ==========")

          QUERIES = {
          
               # Question 1:
               # What is the overall churn rate?
               "Q1 - Overall churn rate": """
                    SELECT
                         COUNT(*) AS total_customers,
                         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
                              AS churned_customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer;
               """,
          
               # Question 2:
               # Which contract type has the highest churn?
               "Q2 - Churn by contract": """
                    SELECT
                         Contract,
                         COUNT(*) AS customers,
                         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
                              AS churned_customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY Contract
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 3:
               # How does churn vary with customer tenure?
               "Q3 - Churn by tenure bucket": """
                    SELECT
                         CASE
                              WHEN tenure <= 12 THEN '0-12 months'
                              WHEN tenure <= 24 THEN '13-24 months'
                              WHEN tenure <= 48 THEN '25-48 months'
                              ELSE '49-72 months'
                         END AS tenure_bucket,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY tenure_bucket
                    ORDER BY MIN(tenure);
               """,
          
               # Question 4:
               # Which payment methods are associated with churn?
               "Q4 - Churn by payment method": """
                    SELECT
                         PaymentMethod,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY PaymentMethod
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 5:
               # Does churn differ by internet service type?
               "Q5 - Churn by internet service": """
                    SELECT
                         InternetService,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY InternetService
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 6:
               # Is churn different for paperless billing customers?
               "Q6 - Churn by paperless billing": """
                    SELECT
                         PaperlessBilling,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY PaperlessBilling
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 7:
               # Does churn differ for senior citizens?
               "Q7 - Churn by senior citizen status": """
                    SELECT
                         SeniorCitizen,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY SeniorCitizen
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 8:
               # How do monthly charges compare between churn groups?
               "Q8 - Monthly charges by churn": """
                    SELECT
                         Churn,
                         COUNT(*) AS customers,
                         ROUND(AVG(MonthlyCharges), 2)
                              AS average_monthly_charges
                    FROM Customer
                    GROUP BY Churn;
               """,
          
               # Question 9:
               # Are customers without security or tech support
               # more likely to churn?
               "Q9 - Churn by security and tech support": """
                    SELECT
                         OnlineSecurity,
                         TechSupport,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM Customer
                    GROUP BY OnlineSecurity, TechSupport
                    ORDER BY churn_rate_pct DESC;
               """,
          
               # Question 10:
               # Does churn vary with the number of add-on services?
               "Q10 - Churn by add-on service count": """
                    WITH customer_services AS (
                         SELECT
                              Churn,
                              (
                                   CASE WHEN OnlineSecurity = 'Yes'
                                   THEN 1 ELSE 0 END
                                   +
                                   CASE WHEN OnlineBackup = 'Yes'
                                   THEN 1 ELSE 0 END
                                   +
                                   CASE WHEN DeviceProtection = 'Yes'
                                   THEN 1 ELSE 0 END
                                   +
                                   CASE WHEN TechSupport = 'Yes'
                                   THEN 1 ELSE 0 END
                              ) AS addon_count
                         FROM Customer
                    )
                    SELECT
                         addon_count,
                         COUNT(*) AS customers,
                         ROUND(
                              100.0 * SUM(
                                   CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END
                              ) / COUNT(*),
                              2
                         ) AS churn_rate_pct
                    FROM customer_services
                    GROUP BY addon_count
                    ORDER BY addon_count;
               """
               }

          with sqlite3.connect(self.DB_Path) as connection:
               for question, query in self.QUERIES.items():
                    print("\n" + "=" * 60)
                    print(f"Question: {question}")
                    print("=" * 60)

                    result = pd.read_sql_query(query, connection)
                    print(result.to_string(index=False))
