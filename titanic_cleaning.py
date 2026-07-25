"""
Titanic Survival Prediction – Data Cleaning Project
====================================================
Steps:
1. Load dataset & basic stats (.info(), .describe())
2. Handle missing Age -> median imputation
3. Handle missing Embarked -> mode imputation
4. Handle missing Cabin -> fill with 'Unknown'
5. Encode Sex -> LabelEncoder
6. Encode Embarked -> OneHotEncoder
7. Visualize Age distribution (histogram + KDE)
8. Output cleaned dataset as Titanic_Cleaned.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# ============================================================
# STEP 1: Load the dataset and display basic stats
# ============================================================
print("=" * 60)
print("STEP 1: LOADING DATASET & BASIC STATS")
print("=" * 60)

df = pd.read_csv("Titanic-Dataset.csv")
print("\nDataset loaded successfully!")
print(f"   Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

print("-" * 40)
print("df.info():")
print("-" * 40)
buffer = io.StringIO()
df.info(buf=buffer)
print(buffer.getvalue())

print("\n" + "-" * 40)
print("df.describe():")
print("-" * 40)
print(df.describe(include='all').to_string())

print("\n" + "-" * 40)
print("Missing Values Count:")
print("-" * 40)
print(df.isnull().sum())

# ============================================================
# STEP 2: Handle missing Age -> median imputation
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: HANDLING MISSING AGE (Median Imputation)")
print("=" * 60)

age_median = df['Age'].median()
print(f"   Age median: {age_median}")
df['Age'] = df['Age'].fillna(age_median)
print(f"   Missing Age values filled with median ({age_median})")

# ============================================================
# STEP 3: Handle missing Embarked -> mode imputation
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: HANDLING MISSING EMBARKED (Mode Imputation)")
print("=" * 60)

embarked_mode = df['Embarked'].mode()[0]
print(f"   Embarked mode: '{embarked_mode}'")
df['Embarked'] = df['Embarked'].fillna(embarked_mode)
print(f"   Missing Embarked values filled with mode ('{embarked_mode}')")

# ============================================================
# STEP 4: Handle missing Cabin -> fill with 'Unknown'
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: HANDLING MISSING CABIN (Fill with 'Unknown')")
print("=" * 60)

missing_cabin_before = df['Cabin'].isnull().sum()
df['Cabin'] = df['Cabin'].fillna('Unknown')
print(f"   {missing_cabin_before} missing Cabin values filled with 'Unknown'")

# ============================================================
# STEP 5: Encode Sex -> LabelEncoder
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: ENCODING SEX (LabelEncoder)")
print("=" * 60)

le_sex = LabelEncoder()
df['Sex_Encoded'] = le_sex.fit_transform(df['Sex'])
sex_mapping = dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))
print(f"   Sex mapping: {sex_mapping}")
print(f"   Sex column encoded -> new column 'Sex_Encoded'")

# ============================================================
# STEP 6: Encode Embarked -> OneHotEncoder
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: ENCODING EMBARKED (OneHotEncoder)")
print("=" * 60)

ohe_embarked = OneHotEncoder(sparse_output=False, dtype=int)
embarked_encoded = ohe_embarked.fit_transform(df[['Embarked']])
embarked_columns = [f"Embarked_{cat}" for cat in ohe_embarked.categories_[0]]
df_embarked = pd.DataFrame(embarked_encoded, columns=embarked_columns, index=df.index)
df = pd.concat([df, df_embarked], axis=1)
print(f"   Embarked categories: {list(ohe_embarked.categories_[0])}")
print(f"   Created columns: {embarked_columns}")
print(f"   Embarked column one-hot encoded -> new columns: {embarked_columns}")

# ============================================================
# STEP 7: Visualize Age distribution
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: VISUALIZING AGE DISTRIBUTION")
print("=" * 60)

plt.figure(figsize=(10, 6))
sns.histplot(df['Age'], bins=30, kde=True, color='steelblue', edgecolor='black')
plt.title('Age Distribution of Titanic Passengers', fontsize=16, fontweight='bold')
plt.xlabel('Age (years)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.axvline(age_median, color='red', linestyle='--', linewidth=2, label=f'Median Age = {age_median}')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('Age_Distribution.png', dpi=150)
print("   Age distribution plot saved as 'Age_Distribution.png'")
plt.close()

# ============================================================
# STEP 8: Output cleaned dataset as new CSV
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: SAVING CLEANED DATASET")
print("=" * 60)

cleaned_file = "Titanic_Cleaned.csv"
df.to_csv(cleaned_file, index=False)
print(f"   Cleaned dataset saved as '{cleaned_file}'")
print(f"   Final shape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\n" + "=" * 60)
print("TITANIC DATA CLEANING COMPLETED SUCCESSFULLY!")
print("=" * 60)
print("\nFinal columns in cleaned dataset:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2}. {col}")
