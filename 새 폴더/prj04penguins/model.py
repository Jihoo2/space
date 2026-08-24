import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# data
df = sns.load_dataset("penguins")
df.to_csv("data/penguins.csv")
# 결측치처리
df = df.dropna().reset_index(drop=True)

# train,test
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = df[features]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)  # stratify (정답지의 비율을 일정하게 맞춰줌)

# 학습
# m = RandomForestClassifier(n_estimators=100, max_depth=3,random_state=42)
m = LogisticRegression(max_iter=5000)# 몇번반복해서 예측할것이냐
m.fit(X_train, y_train)


# 예측
y_pred = m.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("accuracy:", acc)



#혼동행렬
lbs = ["Gentoo","Chinstrap","Adelie"]
cm = confusion_matrix(y_test, y_pred, labels=lbs)
fig, ax =plt.subplots(figsize= (10 ,6))
sns.heatmap(data=cm, annot=True, fmt="d",ax=ax, xticklabels=lbs, yticklabels=lbs,cmap="Blues")
plt.xlabel("예측")
plt.ylabel("실제")
plt.show()

result=classification_report(y_test, y_pred, labels=lbs)
print(result)

'''
precision (정밀도) 진짜 맞춘수/모델의 예측수    
recall     재현율  진짜 맞춘수/실제수         놓치면안되는것
f1 score   정밀도*재현율/정밀도+재현율  *2  딱히몰라도댐
support    
'''