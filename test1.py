import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# 1. 데이터 불러오기

train = pd.read_csv("data/train.csv")



# 2. 데이터 확인

print("===== 데이터 앞부분 =====")
print(train.head())

print("\n===== 데이터 정보 =====")
train.info()

print("\n===== 결측치 확인 =====")
print(train.isnull().sum())



# 3. 그래프 영역 만들기

fig, axes = plt.subplots(2, 3, figsize=(15, 8))



# 4. CryoSleep


print(train.groupby("CryoSleep")["Transported"].mean())

sns.barplot(
    x="CryoSleep",
    y="Transported",
    data=train,
    ax=axes[0, 0]
)

axes[0, 0].set_title("CryoSleep에 따른 Transported 비율")
axes[0, 0].set_xlabel("CryoSleep")
axes[0, 0].set_ylabel("Transported 비율")



# 5. HomePlanet


print(train.groupby("HomePlanet")["Transported"].mean())

sns.barplot(
    x="HomePlanet",
    y="Transported",
    data=train,
    ax=axes[0, 1]
)

axes[0, 1].set_title("HomePlanet에 따른 Transported 비율")
axes[0, 1].set_xlabel("HomePlanet")
axes[0, 1].set_ylabel("Transported 비율")



# 6. Destination


print(train.groupby("Destination")["Transported"].mean())

sns.barplot(
    x="Destination",
    y="Transported",
    data=train,
    ax=axes[0, 2]
)

axes[0, 2].set_title("Destination에 따른 Transported 비율")
axes[0, 2].set_xlabel("Destination")
axes[0, 2].set_ylabel("Transported 비율")



# 7. VIP


print(train.groupby("VIP")["Transported"].mean())

sns.barplot(
    x="VIP",
    y="Transported",
    data=train,
    ax=axes[1, 0]
)

axes[1, 0].set_title("VIP에 따른 Transported 비율")
axes[1, 0].set_xlabel("VIP")
axes[1, 0].set_ylabel("Transported 비율")


# Age 결측치 제거
age_df = train.dropna(subset=["Age"]).copy()

# 나이대 만들기
age_df["AgeGroup"] = pd.cut(
    age_df["Age"],
    bins=[0, 12, 18, 30, 50, 100],
    labels=[
        "어린이",
        "청소년",
        "청년",
        "중년",
        "장년"
    ]
)



# 9. AgeGroup에 따른 Transported


print(age_df.groupby("AgeGroup",observed=True)["Transported"].mean())

sns.barplot(
    x="AgeGroup",
    y="Transported",
    data=age_df,
    ax=axes[1, 1]
)

axes[1, 1].set_title("나이대에 따른 Transported 비율")
axes[1, 1].set_xlabel("나이대")
axes[1, 1].set_ylabel("Transported 비율")

#11 소비 금액 만들기

spend_columns= [
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck"
]
# 결측치 0
for col in spend_columns:
    train[col]= train[col].fillna(0)

#총소비 금액
train["TotalSpend"] = train[spend_columns].sum(axis=1)

# 소비구간
train["SpendGroup"] =pd.cut(
    train["TotalSpend"],
    bins=[-1, 0, 1000, 3000, 10000, float("inf")],
    labels=[
        "0",
        "1~1000",
        "1001~3000",
        "3001~10000",
        "10000 이상"
    ]
)
print(train.groupby("SpendGroup",observed=True)["Transported"].mean())


# 그래프
sns.barplot(
    x="SpendGroup",
    y="Transported",
    data=train,
    ax=axes[1, 2]
)

axes[1, 2].set_title(
    "총 소비 금액에 따른 Transported 비율"
)

axes[1, 2].set_xlabel("총 소비 금액")
axes[1, 2].set_ylabel("Transported 비율")



#그래프 출력

plt.tight_layout()
plt.show()