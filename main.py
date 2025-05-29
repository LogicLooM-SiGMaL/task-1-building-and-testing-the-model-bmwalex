# Please write your code for the best performing system here ...
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score

df = pd.read_csv("Hazards_LABELLED_TRAIN.csv")
df["combined_text"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["combined_text"] = df["combined_text"].astype(str)

test = pd.read_csv("Hazards_UNLABELLED_TEST.csv")
test["combined_text"] = test["title"].fillna("") + " " + test["text"].fillna("")
test["combined_text"] = test["combined_text"].astype(str)

# df["title"] = df["title"].astype(str)
# df["text"] = df["text"].astype(str)
df = df.drop(["title", "text"], axis=1)
X = df.drop(["hazard-type", "product-category"], axis=1)
Y = df[["hazard-type", "product-category"]]
# print(df.columns)
# print(X.columns, Y.columns)
#print(df.isna().sum())

#test = test.drop(test[test['ID'] == '19 Quebec'].index)
from sklearn.preprocessing import LabelEncoder

hazard_le = LabelEncoder()
product_le = LabelEncoder()

Y["hazard-type"] = hazard_le.fit_transform(Y["hazard-type"])

Y["product-category"] = product_le.fit_transform(Y["product-category"])


from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(X, Y , test_size=0.2, random_state=555)

#print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

# print(Y['hazard-type'].value_counts())
# print(Y["product-category"].value_counts())

#print(Y.head)
categorical = df.dtypes=="object"
#print(categorical)
# from sklearn.preprocessing import OneHotEncoder

# ohe = OneHotEncoder()

# x_train_tr = ohe.fit_transform(x_train)
# x_test_tr = ohe.transform(x_test)

# y_train_tr = ohe.fit_transform(y_train)
# y_test_tr = ohe.transform(y_test)

# from xgboost import XGBClassifier
# from sklearn.metrics import classification_report
# from sklearn.metrics import f1_score

# xgb = XGBClassifier()
# xgb.fit(x_train_tr, y_train_tr)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression


ct = ColumnTransformer(transformers=[("tfid_text", TfidfVectorizer(stop_words="english", max_features=3000), 'combined_text'),
                                         
                                     ('country_encode', OneHotEncoder(), ['country']),
                                     ('standard_scale', StandardScaler(), ['year', 'month', 'day'])])

from xgboost import XGBClassifier

pipeline = Pipeline(steps=([('preprocessing', ct), ('classifier', MultiOutputClassifier(XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')))]))

#pipeline = Pipeline(steps=([('preprocessing', ct), ('classifier', MultiOutputClassifier(LogisticRegression(max_iter=1000)))]))

pipeline.fit(x_train, y_train)

y_pred = pipeline.predict(x_test)

# y_pred = xgb.predict(x_test_tr)

# cr = classification_report(y_test_tr, y_pred)
# print(cr)
f1_hazard = f1_score(y_test["hazard-type"], y_pred[:, 0], average="micro")
f1_product = f1_score(y_test["product-category"], y_pred[:, 1], average="micro")

print(f1_hazard, f1_product)

print("Hazard Type Report:\n", classification_report(y_test["hazard-type"], y_pred[:, 0]))
print("Product Category Report:\n", classification_report(y_test["product-category"], y_pred[:, 1]))


pipeline.fit(X, Y)
final_pred = pipeline.predict(test)

submission_df = pd.DataFrame(final_pred, columns=["hazard", "product"])
submission_df.insert(0, "ID", test["ID"])
submission_df["hazard"] = hazard_le.inverse_transform(submission_df["hazard"])
submission_df["product"] = product_le.inverse_transform(submission_df["product"])

submission_df.to_csv("preds.csv", index=False)