# Assignment Five: Data Visualization & Preprocessing

This is my fifth assignment for the Route AI & ML Diploma (C12). The goal was to take the Stroke Prediction dataset from Kaggle and get it ready for a model: look at the data, clean it, split it, encode it, scale it and fix the class imbalance. The dataset is `healthcare-dataset-stroke-data.csv`, with 5,110 patients and 12 columns. The target is `stroke` (0 = no stroke, 1 = stroke).

I kept the notebook simple. Every step has a short note on what it does, a code cell, and the output right below it, so you can read it from top to bottom.

## What I found

- **Imbalance:** only 249 patients (4.9%) had a stroke, against 4,861 who did not.
- **Missing values:** only `bmi` had missing values (201). I filled them with the mean.
- **Cleaning:** I dropped the one `Other` gender record, there were no duplicates, and I dropped `id`.
- **Outliers:** the IQR check flagged 627 glucose values, 84 of them in stroke patients. I kept them on purpose, because high glucose is a real medical signal and not a mistake.
- **Risk factors:** age is the strongest one (correlation 0.25) and bmi is the weakest (0.04). Hypertension raises the stroke rate from 4.0% to 13.3%, and heart disease from 4.2% to 17.0%.
- **Split:** 80/20 with `random_state=42`. Train is 4,087 rows and test is 1,022.
- **After SMOTE:** the training set goes from 3,888 vs 199 to 3,888 vs 3,888. The test set is not touched.

## The 7 parts

1. Load the data, show the first rows, `info()` and `describe()`.
2. EDA: stroke countplot, countplots by gender, work type and smoking status, histograms with KDE, correlation heatmap.
3. Cleaning: missing values, duplicates, drop `id`, glucose boxplot and IQR check.
4. Split into train and test.
5. Encode the 5 categorical columns with `OneHotEncoder`, fitted on train only.
6. Scale `age`, `avg_glucose_level` and `bmi` with `RobustScaler`, fitted on train only. I picked it because the outliers are still in the data.
7. Balance the training set with SMOTE.

The notebook ends with a conclusion: a high-risk patient persona and a summary of the findings.

## A couple of things I paid attention to

- The encoder and the scaler are fitted on the training data only, then applied to the test data, so nothing leaks from test into train.
- SMOTE is applied to the training set only.
- The final data has 17 features: `x_train` is (7776, 17) and `x_test` is (1022, 17).

## Files

| File | What it is |
|---|---|
| `Assignment_Five_Preprocessing.ipynb` | The notebook with all 7 parts and the conclusion. It runs from top to bottom with no errors. |
| `healthcare-dataset-stroke-data.csv` | The original dataset |

## Run it yourself

```bash
git clone https://github.com/ahmedtolba481/Assignment-Five-Data-Visualization-Preprocessing.git
cd Assignment-Five-Data-Visualization-Preprocessing
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
jupyter notebook Assignment_Five_Preprocessing.ipynb
```

Python 3, Pandas, Seaborn, scikit-learn and imbalanced-learn. Route AI & ML Diploma, C12.
