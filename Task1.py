import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load and inspect the raw dataset
df = pd.read_csv('pv_dataset_student.csv')
num_cols = ['Irradiance_Wm2', 'Ambient_Temp_C', 'Panel_Temp_C', 'Output_kW']

print("--- Dataset Info ---")
print(df.info())
print("\n--- Summary Statistics (Before Cleaning) ---")
print(df.describe())

# 2. Document initial missing values per column
print("\n--- Initial Missing Values ---")
print(df.isnull().sum())

# Box plots to visually inspect outliers
df[num_cols].plot(kind='box', subplots=True, layout=(1, 4), figsize=(14, 4), title='Outlier Inspection')
plt.tight_layout()
plt.savefig('boxplots_before_cleaning.png')
plt.show()

# 3. Detect and list outliers using IQR for all 4 numeric columns, then replace with NaN
print("\n--- Detected Outliers ---")
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
    print(f"\nColumn: {col} | Bounds: [{lower_bound:.2f}, {upper_bound:.2f}] | Count: {outliers.sum()}")
    if outliers.any():
        print(df.loc[outliers, ['Date', 'Site', 'Hour', col]])
    
    # Replace outliers with NaN
    df.loc[outliers, col] = np.nan

# 4. Sort and interpolate linearly within each Site and Date only
df = df.sort_values(['Site', 'Date', 'Hour']).reset_index(drop=True)

for col in num_cols:
    df[col] = df.groupby(['Site', 'Date'])[col].transform(
        lambda s: s.interpolate(method='linear', limit_direction='both')
    )

# Confirm no missing values remain
print("\n--- Remaining Missing Values After Interpolation ---")
print(df.isnull().sum())
assert df[num_cols].isnull().sum().sum() == 0, "Warning: Some NaN values still remain!"

# Save cleaned dataset
df.to_csv('pv_dataset_cleaned.csv', index=False)
print("\nSaved cleaned dataset to pv_dataset_cleaned.csv")