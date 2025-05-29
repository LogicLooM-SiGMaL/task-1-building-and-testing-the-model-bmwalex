import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier

# Load data
df = pd.read_csv("Hazards_LABELLED_TRAIN.csv")
df["combined_text"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["combined_text"] = df["combined_text"].astype(str)

test = pd.read_csv("Hazards_UNLABELLED_TEST.csv")
test["combined_text"] = test["title"].fillna("") + " " + test["text"].fillna("")
test["combined_text"] = test["combined_text"].astype(str)

# Feature Engineering
df["text_length"] = df["combined_text"].apply(len)
df["num_words"] = df["combined_text"].apply(lambda x: len(x.split()))
test["text_length"] = test["combined_text"].apply(len)
test["num_words"] = test["combined_text"].apply(lambda x: len(x.split()))

# Drop unused columns
df = df.drop(["title", "text"], axis=1)
test = test.drop(["title", "text"], axis=1)

# Target Encoding
Y = df[["hazard-type", "product-category"]].copy()
hazard_le = LabelEncoder()
product_le = LabelEncoder()
Y["hazard-type"] = hazard_le.fit_transform(Y["hazard-type"])
Y["product-category"] = product_le.fit_transform(Y["product-category"])

# Inputs
X = df.drop(["hazard-type", "product-category"], axis=1)

# Split
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=555, stratify=Y["hazard-type"])

# Column Transformer
ct = ColumnTransformer(transformers=[
    ("tfid_text", TfidfVectorizer(
        stop_words="english", 
        max_features=5000, 
        ngram_range=(1, 2), 
        min_df=3, 
        max_df=0.8), 'combined_text'),
    ("country_encode", OneHotEncoder(handle_unknown="ignore"), ['country']),
    ("scale", StandardScaler(), ['year', 'month', 'day', 'text_length', 'num_words'])
])

# Base Classifier
base_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')

# Pipeline
pipeline = Pipeline(steps=[
    ('preprocessing', ct), 
    ('classifier', MultiOutputClassifier(base_model))
])

# Grid Search for hyperparameter tuning
param_grid = {
    'classifierestimatorestimatormax_depth': [4, 6],
    'classifierestimatorestimatorlearning_rate': [0.05, 0.1],
    'classifierestimatorestimator__n_estimators': [100, 200]
}

grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted', verbose=1, n_jobs=-1)
grid.fit(x_train, y_train)

# Best model evaluation
best_model = grid.best_estimator_
y_pred = best_model.predict(x_test)

# Scores
f1_hazard = f1_score(y_test["hazard-type"], y_pred[:, 0], average="weighted")
f1_product = f1_score(y_test["product-category"], y_pred[:, 1], average="weighted")
print(f"F1 Score (Hazard-type): {f1_hazard:.4f}")
print(f"F1 Score (Product-category): {f1_product:.4f}")

print("\nHazard Type Report:\n", classification_report(y_test["hazard-type"], y_pred[:, 0]))
print("Product Category Report:\n", classification_report(y_test["product-category"], y_pred[:, 1]))

# Retrain on all data for submission
best_model.fit(X, Y)
final_pred = best_model.predict(test)

# Prepare submission
submission_df = pd.DataFrame(final_pred, columns=["hazard", "product"])
submission_df.insert(0, "ID", test["ID"])
submission_df["hazard"] = hazard_le.inverse_transform(submission_df["hazard"])
submission_df["product"] = product_le.inverse_transform(submission_df["product"])
submission_df.to_csv("submission.csv", index=False)