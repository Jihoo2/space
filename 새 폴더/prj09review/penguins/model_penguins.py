import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from sklearn.metrics import confusion_matrix

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

#데이터 준비
df= sns.load_dataset("penguins")

#데이터 전처리(결측치,중복,인코딩,스케일,파생칼럼)
df = df.dropna()


#학습용 시험 분류
features =['bill_length_mm','bill_depth_mm','flipper_length_mm','body_mass_g']
X = df[features]
y = df['species']
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#학습
# m=RandomForestClassifier(max_depth=5,n_estimators=100,random_state=42)
m=LogisticRegression(max_iter=5000)
m.fit(X_train,y_train)
#예측
y_pred = m.predict(X_test)
#평가
acc_score = accuracy_score(y_test,y_pred)
print("acc_score:",acc_score)

# cm=confusion_matrix = confusion_matrix(y_test,y_pred)
# print(cm)
# plt.figure(figsize=(8,6))
# sns.heatmap(cm,
#             annot=True,
#             xticklabels=["Adelie","Chintrap","Gentoo"],
#             yticklabels=["Adelie","Chintrap","Gentoo"],
#             )
# plt.ylabel("실제")
# plt.xlabel("예측")
# plt.show()
print(m.coef_)
# cr =classification_report(y_test,y_pred)
# print(cr)