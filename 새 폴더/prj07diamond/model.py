import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

#데이터준비
df= sns.load_dataset("diamonds")

#결측치 처리
# a=df["x"] > 0
# b=df["y"] > 0
# c=df["z"] > 0
#데이터 전처리: 결측치, 중복 , 제거 ,인코딩 ,trains test
df=df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)].reset_index(drop=True)
cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_order = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
clar_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

temp=[]

# for x in df["color"]:
#     if x == "J":
#         temp.append(0)
#     elif x == "I":
#         temp.append(1)
#     elif x == "H":
#         temp.append(2)
#     elif x == "G":
#         temp.append(3)
#     elif x == "F":
#         temp.append(4)
#     elif x == "E":
#         temp.append(5)
#     elif x == "D":
#         temp.append(6)


df["cut_o"]=df["cut"].map({v:i for i,v in enumerate(cut_order)})

df["color_o"]=df["color"].map({v:i for i,v in enumerate(color_order)})
df["clar_o"]= df["clarity"].map({v:i for i,v in enumerate(clar_order)})

#사용할 특성
features = ['carat', 'cut_o', 'color_o', 'clar_o']
X = df[features]
y = df['price']
#학습 데이터/테스트 데이터 분리
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,
)



# 모델
# m = LinearRegression()
m = RandomForestRegressor(random_state=42,n_estimators=100)
    
#학습
m.fit(X_train, y_train)

# 예측
y_pred = m.predict(X_test)

# 결과
mae = mean_absolute_error(y_test, y_pred)
rmse=np.sqrt(mean_squared_error(y_test, y_pred))
r2s=r2_score(y_test, y_pred)

print("mae:",mae)
print("rmse:",rmse)
print("r2s:",r2s)
# sr=pd.Series(m.coef_,index=features)
# print(sr)




