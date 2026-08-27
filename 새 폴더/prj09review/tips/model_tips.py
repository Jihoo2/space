import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 데이터 불러오기
df = sns.load_dataset("tips")
df.to_csv("tips.csv")

# 전처리
df['tip_pct'] = df['tip'] / df["total_bill"] * 100

features = ['total_bill','size','tip_pct']

# X,y
X = df[features]
y = df['tip']
#
X_train ,X_test ,y_train ,y_test =train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 학습
# print(X_train.shape)
# print(X_test.shape)
# print(y_train.shape)
# print(y_test.shape)
#
m =LinearRegression()
m.fit(X_train,y_train)
y_pred=m.predict(X_test)

x=r2_score(y_test,y_pred)
print(x)
