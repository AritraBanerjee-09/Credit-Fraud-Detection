# 💳 Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using classification models including Logistic Regression, Random Forest, and XGBoost.

---

## 📁 Dataset

- **Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **File:** `creditcard.csv`
- **Shape:** 73,377 rows × 31 columns
- **Features:** `Time`, `V1–V28` (PCA-transformed), `Amount`, `Class`
- **Target:** `Class` → `0` = Non-Fraud, `1` = Fraud
- **Class Imbalance:** Only ~0.24% of transactions are fraudulent

---

## 🔍 Project Structure
```
├── Credit_Fraud_Detection.ipynb   # Main Colab notebook
├── creditcard.csv                 # Dataset (not included, download from Kaggle)
├── best_model.pkl                 # Saved best model (XGBoost Tuned)
└── README.md                      # Project documentation
```

---

## 🧹 Data Preprocessing

- Checked and handled **missing values** (dropped 1 NaN row in Class, Amount, V26–V28)
- Removed **282 duplicate rows**
- Applied **StandardScaler** to normalize features
- Used **SMOTE** (Synthetic Minority Oversampling Technique) to handle class imbalance

---

## 📊 Exploratory Data Analysis (EDA)

- Distribution plots for `Time` and `Amount`
- Boxplots and Violin plots for all V1–V28 features
- Class distribution count plot (fraud vs non-fraud)
- Correlation heatmap across all features
- Bivariate boxplots comparing each feature against `Class`

---

## 🤖 Models Used

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosting classifier |
| XGBoost Tuned | XGBoost with GridSearchCV hyperparameter tuning |

---

## 📈 Evaluation Metrics

Each model was evaluated using:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **ROC-AUC Score**
- **ROC Curves** (plotted for all models)

---

## 🛠️ Libraries & Dependencies
```python
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
joblib
```

Install all dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib
```

---

## 🚀 How to Run

1. Clone the repository:
```bash
git clone https://github.com/your-username/credit-fraud-detection.git
cd credit-fraud-detection
```

2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the project folder.

3. Open the notebook in Google Colab or Jupyter:
```bash
jupyter notebook Credit_Fraud_Detection.ipynb
```

4. Run all cells in order.

---

## 📌 Key Findings

- The dataset is **highly imbalanced** — only 178 out of 73,094 transactions are fraudulent (0.24%)
- Features `V1–V28` are already PCA-transformed for privacy
- XGBoost (Tuned) achieved the best overall performance across all metrics
- SMOTE significantly improved recall for the minority fraud class

---

## 🙋 Author

**Aritra Banerjee**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/aritra-banerjee-/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AritraBanerjee-09)


