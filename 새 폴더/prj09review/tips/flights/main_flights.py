import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

#데이터
df = sns.load_dataset("flights")
df.to_csv("flights.csv")

#구조파악
# 전처리 (결측치,중복제거, 인코딩,파생컬럼,사이즈)
pd.to_datetime(
    df["year"].astype(str)+"-"+df["month"].astype(str)
    , format="%Y-%m"
)
df=df.sort_values('date').reset_index(drop=True)
#단변량

#이변량
#상관관계
#학습
#예측
#