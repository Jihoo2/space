import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.family'] = ['Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

df= sns.load_dataset("diamonds")
df.to_csv("data/diamonds.csv")
cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
num_cols = ['carat','depth','table','price','x','y','z']

df[num_cols].corr()


# sns.pairplot(df)
# fig,axes = plt.subplots(1,2,figsize=(15,5))


# cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
# sns.boxplot(data=df,x="cut",y="price", ax=axes[0])
# sns.boxplot(data=df,x="clarity",y="price", ax=axes[1])
# plt.show()
#
#




# sns.scatterplot(
#     data=df,
#     x="carat",
#     y="price",
#     ax=axes[0,0],
#     alpha=0.3
# )
# axes[0,0].set_title("carat에 따른가격")
# axes[0,0].set_xlabel("캐럿")
# axes[0,0].set_ylabel("가격")
#
# sns.histplot(
#     data=df,
#     x="price",
#     bins=20,
#     ax=axes[0,1]
# )
# axes[0,1].set_title("다이아몬드 가격 분포")
# axes[0,1].set_xlabel("가격")
# axes[0,1].set_ylabel("갯수")
#
#
# sns.boxplot(
#     data=df,
#     x="cut",
#     y="price",
#     ax=axes[1, 0]
# )
#
# axes[1, 0].set_title("컷 등급에 따른 가격")
# axes[1, 0].set_xlabel("컷 등급")
# axes[1, 0].set_ylabel("가격")
#
#
#
# price_by_color = df.groupby("color")["price"].mean()
#
# sns.barplot(
#     x=price_by_color.index,
#     y=price_by_color.values,
#     ax=axes[1, 1]
# )
#
# axes[1, 1].set_title("색상별 평균 가격")
# axes[1, 1].set_xlabel("색상")
# axes[1, 1].set_ylabel("평균 가격")
#







plt.show()