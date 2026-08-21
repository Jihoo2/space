from unittest import result

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 데이터
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# 전처리
for df in [train, test]:
    df["Age"] = df["Age"].fillna(df.groupby("Pclass")["Age"].transform("median"))
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Sex"] = (df["Sex"] == "Female").astype(int)
# 특징 고르기
features = ['Sex','Pclass','Age']
X = train[features]
y = train['Survived']

#학습
m = RandomForestClassifier(n_estimators=100, random_state=42,max_depth=2)#max_depth 최대값
m.fit(X, y)



# predict
result=m.predict(test[features])
test["Survived"] = result



# 결과물저장
test[["PassengerId","Survived"]].to_csv('data/result.csv', index=False)
