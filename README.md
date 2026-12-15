# Bank GoodCredit – Credit Default Risk Prediction

![Python](https://img.shields.io/badge/Python-Data%20Science-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-green)
![Domain](https://img.shields.io/badge/Domain-Banking%20%26%20Finance-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

## Project Overview

Bank GoodCredit is a data science internship project focused on assessing the creditworthiness of existing credit card customers and identifying potential credit default risk using machine learning.

The project implements an end-to-end classification workflow, from database extraction and exploratory data analysis to feature engineering, class imbalance handling, model evaluation and model serialization.

- **Project ID:** PRCL-0015
- **Project Team ID:** PTID-CDS-JUL-26-11186
- **Institute:** DataMites
- **Domain:** Banking and Finance
- **Problem type:** Binary classification

## Business Objective

The bank aims to reduce credit default risk by identifying customers who may be more likely to default. The implemented solution predicts the binary target `Bad_label` rather than a calibrated numerical credit score.

- `0`: Non-default / good customer
- `1`: Default / bad customer

## Dataset Description

Data was extracted from a MySQL database containing three tables:

| Table | Description |
|---|---|
| `Cust_Account` | Account details, credit amounts, outstanding balances and payment history |
| `Cust_Demographics` | Customer characteristics, credit card categories and target label |
| `Cust_Enquiry` | Credit enquiry dates, purposes and amounts |

The account and demographics tables were cleaned and merged using `customer_no`. The enquiry table was explored but excluded from the final modeling dataset based on the notebook's analysis.

The merged dataset contained **186,329 rows and 60 columns**, with approximately **3.55% positive/default cases** and no missing values after initial cleaning.

## Technologies Used

- Python, Jupyter Notebook
- Pandas, NumPy
- Matplotlib, Seaborn
- MySQL Connector
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Joblib

## Project Workflow

```mermaid
flowchart TD
    A[MySQL Data Extraction] --> B[Data Cleaning and EDA]
    B --> C[Merge Account and Demographics Data]
    C --> D[Feature Engineering]
    D --> E[Train-Test Split]
    E --> F[Preprocessing and Encoding]
    F --> G[SMOTE on Training Data]
    G --> H[Model Training and Tuning]
    H --> I[Model Evaluation]
    I --> J[Export Tuned XGBoost Model]
```

## Exploratory Data Analysis

Univariate, bivariate and multivariate analysis were performed using distribution plots, box plots, bar plots and correlation heatmaps.

Key observations:

- Credit amounts and outstanding balances exhibited strong right skewness and extreme values.
- High credit amount and current balance showed a strong positive correlation (approximately 0.76).
- Several anonymized features exhibited high multicollinearity.
- The target variable was severely imbalanced, with default cases representing only a small proportion of observations.

## Feature Engineering and Preprocessing

- Removed redundant identifiers, selected date fields, highly correlated features and columns with excessive missing values.
- Created `Years_old_acc` to represent account age in years.
- Created `credit_utilization_ratio` using `cur_balance_amt / (high_credit_amt + 1)` as a proxy for credit utilization.
- Split the data into 80% training and 20% testing sets using `random_state=43`.
- Applied IQR-based outlier capping using training-set thresholds.
- Applied Yeo-Johnson power transformation to selected positively skewed features.
- Used binary encoding, one-hot encoding and frequency encoding for categorical variables.
- Applied StandardScaler and SMOTE oversampling to the training data as part of the modeling workflow.

## Machine Learning Models

The notebook evaluates Logistic Regression, Decision Tree, Random Forest, Artificial Neural Network (MLPClassifier) and XGBoost. K-fold cross-validation and RandomizedSearchCV were used for model comparison and selected hyperparameter tuning.

## Model Performance

The following accuracy values are taken from the saved notebook outputs; the models have not been independently rerun for this README.

| Model | Test accuracy | Reported training accuracy |
|---|---:|---:|
| Logistic Regression | 96.42% | 50.01% |
| Decision Tree | 96.64% | 100.00% |
| Tuned Decision Tree | 76.20% | 76.84% |
| Random Forest | 98.99% | 100.00% |
| Tuned Random Forest | 98.89% | 99.99% |
| Artificial Neural Network | 81.54% | 90.05% |
| XGBoost | 97.47% | 98.20% |
| Tuned XGBoost | 89.99% | 90.26% |

Training scores are reported on the oversampled training data, although the baseline Logistic Regression was fitted on the original training split.

### Exported Model: Tuned XGBoost

| Metric | Value |
|---|---:|
| Test accuracy | 89.99% |
| Default-class precision | 17% |
| Default-class recall | 46% |
| Default-class F1-score | 25% |
| ROC-AUC (computed from hard predictions) | 0.6865 |

**Confusion matrix:**

| Actual / Predicted | Non-default | Default |
|---|---:|---:|
| Non-default | 32,928 | 3,004 |
| Default | 725 | 609 |

Random Forest achieved the highest reported test accuracy and mean cross-validation accuracy. The notebook exports the tuned XGBoost model and includes feature importance analysis. These results do not establish that the exported model is optimal for credit risk decisions.

## Repository Contents

- `final Bank GoodCredit .ipynb` — complete analysis and modeling notebook (original uploaded filename).
- `README.md` — project documentation.
- `bank good credit.pkl` — model artifact generated by the notebook when the serialization cell runs successfully.

## Installation and Usage

1. Clone or download this repository from GitHub.
2. Open a terminal in the project directory and install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn mysql-connector-python scikit-learn imbalanced-learn xgboost joblib notebook
```

3. Obtain authorized access to the source database or equivalent anonymized data. Configure the database connection using environment variables or a secure local configuration; never commit credentials.
4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `final Bank GoodCredit .ipynb` and run the cells sequentially. The final cell saves the trained tuned XGBoost classifier using Joblib.

## Limitations and Future Improvements

- Evaluate precision, recall, PR-AUC and probability-based ROC-AUC rather than relying on accuracy for imbalanced data.
- Apply SMOTE inside each cross-validation training fold to avoid optimistic validation results.
- Use customer-grouped or time-based validation to reduce potential leakage from repeated customer records.
- Save the fitted preprocessing steps together with the model for reproducible inference.
- Calibrate predicted probabilities, evaluate decision thresholds and assess fairness before any real-world lending application.
- Remove sensitive credentials and ensure customer data is anonymized before sharing the repository publicly.

## Conclusion

This project demonstrates practical skills in SQL-based data extraction, data cleaning, exploratory analysis, feature engineering, imbalanced classification, hyperparameter tuning and model evaluation. The results highlight the importance of evaluating minority-class performance when developing credit default risk models.

This repository is intended for educational and portfolio purposes, not production lending decisions.
