import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = sns.load_dataset("diamonds")
df.to_csv("diamonds.csv")

# print(df.describe(include="category"))
# 전처리

# sr= df["x"] == 0
# result = sr.sum()
# print(result)
# result1 = df['x'] > 0
# result2 = df['y'] > 0
# result3 = df['z'] > 0
#
# df = df[result1]
# df = df[result2]
# df = df[result3]

# temp=result1 & result2 & result3
df = df[(df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0)]



num_cols = ["x", "y", "z"]

for col in num_cols:
    df = df[df[col] > 0]

print(df.shape)

#단변량

# fig,axes = plt.subplots(1,2,figsize=(10,8))
# sns.histplot(data=df['price'], bins=10, ax=axes[0])
# sns.histplot(data=df['carat'], bins=20, ax=axes[1])




#이변량
fig, axes = plt.subplots(1,3,figsize=(15,8))
sns.scatterplot(x='carat',y='price',data=df,ax=axes[0],alpha=0.3)

#상관관계
num_colms = ['carat', 'depth','table','price','x','y','z']
result = df[num_colms].corr()
print(result)






