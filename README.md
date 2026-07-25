# Titanic Data Cleaning

A Python-based data cleaning project for the Titanic passenger dataset. This project performs essential data preprocessing steps to prepare the Titanic dataset for machine learning or analysis.

## 📋 Project Overview

This project cleans the Titanic passenger dataset by handling missing values, encoding categorical variables, and generating visualizations. The cleaned dataset is ready for use in predictive modeling tasks (e.g., survival prediction).

## 🗂 Dataset

- **Original:** `Titanic-Dataset.csv` (891 rows, 12 columns)
- **Cleaned:** `Titanic_Cleaned.csv` (891 rows, 16 columns)

## 🔧 Data Cleaning Steps

| Step | Action | Description |
|------|--------|-------------|
| 1 | **Load Dataset** | Load CSV and display basic stats (`.info()`, `.describe()`) |
| 2 | **Missing Age** | Median imputation (filled 177 missing values with median age 28.0) |
| 3 | **Missing Embarked** | Mode imputation (filled 2 missing values with mode 'S') |
| 4 | **Missing Cabin** | Filled 687 missing values with 'Unknown' |
| 5 | **Encode Sex** | LabelEncoder (male → 1, female → 0) |
| 6 | **Encode Embarked** | OneHotEncoder (created columns: Embarked_C, Embarked_Q, Embarked_S) |
| 7 | **Visualize Age** | Histogram + KDE plot with median marker |
| 8 | **Save Cleaned Data** | Output as `Titanic_Cleaned.csv` |

## 📊 Output Files

| File | Description |
|------|-------------|
| `Titanic_Cleaned.csv` | Cleaned dataset with 16 columns |
| `Age_Distribution.png` | Age distribution histogram with KDE curve |

## 🚀 Usage

### Prerequisites

- Python 3.x
- Required packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

### Run the Script

```bash
python titanic_cleaning.py
```

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## 📁 Project Structure

```
Titanic_Data_Cleaning/
├── titanic_cleaning.py      # Main data cleaning script
├── Titanic-Dataset.csv      # Original raw dataset
├── Titanic_Cleaned.csv      # Cleaned output dataset
├── Age_Distribution.png     # Age distribution visualization
├── README.md                # Project documentation
├── TODO.md                  # Task tracking
└── .gitignore               # Git ignore rules
```

## 🧹 Features

- Handles missing values (Age, Embarked, Cabin)
- Encodes categorical variables (Sex, Embarked)
- Visualizes data distributions
- Outputs clean, analysis-ready dataset

## 📝 License

This project is for educational purposes.

