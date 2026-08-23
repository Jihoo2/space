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
#EDA 한거 추가
    df["Age"] = df["Age"].fillna(df["Age"].median())
    # VIP
    df["VIP"] = df["VIP"].fillna(False)
    df["VIP"] = df["VIP"].astype(int)

    #소비금액 결측치
    spend_columns = [
        "RoomService",
        "FoodCourt",
        "ShoppingMall",
        "Spa",
        "VRDeck"
    ]

    for col in spend_columns:
        df[col] = df[col].fillna(0)
    #총 소비금액
    df["TotalSpend"] = df[spend_columns].sum(axis=1)

train["Transported"] = train["Transported"].astype(int)




#특징고르기
X = train[["CryoSleep","Age","TotalSpend","VIP"]]
y = train["Transported"]



# 학습
m = RandomForestClassifier(n_estimators=100, random_state=42,max_depth=1)
m.fit(X, y)




# predict
result = m.predict(test[["CryoSleep","Age","TotalSpend","VIP"]])
# 결과물 저장
test["Transported"] = result.astype(bool)

test[["PassengerId", "Transported"]].to_csv("data/result.csv",index=False)
print(test[["PassengerId", "Transported"]].head())