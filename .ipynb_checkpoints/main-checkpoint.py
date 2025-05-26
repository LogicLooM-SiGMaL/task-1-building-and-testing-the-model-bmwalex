# Please write your code for the best performing system here ...
import numpy as np
import pandas as pd

df = pd.read_csv("task-1-building-and-testing-the-model-bmwalex\Hazards_LABELLED_TRAIN.csv")

X = df.drop(["hazard-type", "product-category"], axis=1)
Y = df[["hazard-type", "product-category"]]
# print(df.columns)
# print(X.columns, Y.columns)


from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(X, Y , test_size=0.2, random_state=555)

#print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

# print(Y['hazard-type'].value_counts())
# print(Y["product-category"].value_counts())

#print(Y.head)
categorical = df.dtypes=="object"
print(categorical)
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

# y_pred = xgb.predict(x_test_tr)

# cr = classification_report(y_test_tr, y_pred)
# f1 = f1_score(y_test_tr, y_pred)


# print(cr)
# print(f1)
