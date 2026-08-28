import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# =========================
# 데이터 준비
# =========================

df = sns.load_dataset("diamonds")
df.to_csv("diamonds.csv", index=False)


# =========================
# 전처리
# =========================

df = df[(df['x'] > 0) &
        (df['y'] > 0) &
        (df['z'] > 0)]

print("데이터 크기:", df.shape)


# =========================
# 단변량
# =========================

# fig, axes = plt.subplots(1, 2, figsize=(10, 8))
# sns.histplot(data=df['price'], bins=10, ax=axes[0])
# sns.histplot(data=df['carat'], bins=20, ax=axes[1])


# =========================
# 이변량
# =========================

fig, axes = plt.subplots(1, 3, figsize=(15, 8))

sns.scatterplot(
    x='carat',
    y='price',
    data=df,
    ax=axes[0],
    alpha=0.3
)

axes[0].set_title("캐럿과 가격")


# =========================
# 상관관계
# =========================

num_cols = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']

result = df[num_cols].corr()

print(result)


# =========================
# 모델 학습
# =========================

# 입력 데이터(X)
features = ['carat', 'depth', 'table', 'x', 'y', 'z']

X = df[features]#독립변수 여긴 정하기 나름  ,어? 캐럿이 가격에 영향을 준거같은데?

# 정답 데이터(y)
y = df['price']# 종속변수


# 학습 데이터 / 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# =========================
# 선형회귀 모델 생성
# =========================

model = LinearRegression()


# 학습
model.fit(X_train, y_train)


# =========================
# 예측
# =========================

y_pred = model.predict(X_test)


# =========================
# 평가
# =========================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2  :", r2)


# =========================
# 실제값 vs 예측값
# =========================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.3)

plt.xlabel("실제 가격")
plt.ylabel("예측 가격")
plt.title("실제 가격 vs 예측 가격")

plt.show()