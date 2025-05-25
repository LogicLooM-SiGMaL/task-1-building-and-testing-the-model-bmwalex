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

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
