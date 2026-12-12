import pandas as pd

# Load the full CSV file
df = pd.read_csv("data/full_customer_data.csv")

# Check the unique values in likely intent-related columns
print("Unique in issue_area:", df['issue_area'].unique())
print("\nUnique in issue_category:", df['issue_category'].unique())
print("\nUnique in product_category:", df['product_category'].unique())
