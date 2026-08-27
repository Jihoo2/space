import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


#데이타
df = sns.load_dataset("titanic")
df.to_csv("titanic.csv")

#데이터 구경 결측치 확인

# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.isna().sum())
# print(df.sample())



#단변량  ...이런항목이있구나 이렇게 생겼구나



#이변량,,,  애랑 재랑 관계가 있구나 ,,

#상관관계(숫자만 뽑아서 관계계수 확인해보기,히트맵)

