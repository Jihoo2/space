import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 데이터 불러오기
df = sns.load_dataset("diamonds")

# 데이터 확인
# print(df.head())
# print(df.shape)
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
fig, axes = plt.subplots(2,2,figsize=(12,8))
sns.scatterplot(data=df, x="carat", y="price",ax=axes[0,0])

axes[0,0].set_title("캐럿과 가격의 관계")

sns.barplot(x="cut",y="price",data=df,ax=axes[0, 1])

axes[0, 1].set_title("컷에 따른 평균 가격")

sns.barplot(x="color",y="price",data=df,ax=axes[1, 0])

axes[1, 0].set_title("색상에 따른 평균 가격")

sns.barplot(x="clarity",y="price",data=df,ax=axes[1, 1])

axes[1, 1].set_title("투명도에 따른 평균 가격")


plt.tight_layout()

plt.show()

### Diamonds 인사이트
'''
1. Carat
   - 캐럿이 높아질수록 가격이 증가하는 강한 경향이 나타난다.

2. Cut
   - 컷 등급에 따라 평균 가격에 차이가 있지만,
     컷 품질이 좋다고 가격이 반드시 높은 것은 아니다.

3. Color
   - 색상 등급에 따라 평균 가격에 차이가 나타나며,
     D에서 J로 갈수록 평균 가격이 증가하는 경향이 나타난다.

4. Clarity
   - 투명도 등급에 따라 평균 가격 차이가 나타나지만,
     투명도가 좋을수록 가격이 단순하게 증가하지는 않는다.
'''