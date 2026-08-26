from unittest import result

import seaborn as sns
from matplotlib import pyplot as plt


df= sns.load_dataset("mpg")
# df.to_csv("data/mpg.csv")

# print(df.head())
# print(df.info())
# print(df.describe())
print(df.isna().sum())


#결측치
df['horsepower']=df['horsepower'].fillna(df['horsepower'].median())





#단변량분석
#
# fig, axes = plt.subplots(1,2,figsize=(10,5))
#
# sns.histplot(df['mpg'], bins=25 ,ax=axes[0])
# sns.histplot(df['weight'], bins=25 ,ax=axes[1])
#
# plt.show()
#


#이변량 분석
# fig,axes = plt.subplots(1,2,figsize=(15,5))
#
# sns.scatterplot(data=df,x="weight",y="mpg",ax=axes[0],hue="origin")
# sns.lineplot(data=df,x="model_year",y="mpg",ax=axes[1],marker="o")

num_colos= ['mpg','cylinders','displacement','horsepower','weight','acceleration','model_year']
cor = df [num_colos].corr()
plt.figure(figsize=(15,10))
sns.heatmap(cor,annot=True,cmap="coolwarm")

plt.show()


