import pandas as pd
from sklearn.ensemble import RandomForestClassifier


#데이터 불러오기

train=pd.read_csv('data/train.csv')
test=pd.read_csv('data/test.csv')
# print(train.head())
# print(train.shape)
print(train.columns)
# print(train.info)
# print(train.describe())
# print(train.isnull().sum())



# 전처리
for df in [train,test]:
    df["CryoSleep"] = df["CryoSleep"].fillna(False)
    df["CryoSleep"] = df["CryoSleep"].astype(int)

train["Transported"] = train["Transported"].astype(int)

#특징고르기

# 학습

# predict

# 결과물 저장

