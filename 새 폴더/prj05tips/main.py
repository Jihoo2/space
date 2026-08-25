import seaborn as sns
import matplotlib.pyplot as plt
from pandas.core.methods import describe

plt.rcParams['font.family'] = ['Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

#data
df= sns.load_dataset('tips')
df.to_csv("data/tips.csv")

#누가팁을 많이 줄까?
# plt.figure(figsize=(8,6))
# sns.scatterplot(data=df, x="total_bill", y="tip",hue="smoker")
# plt.title("Total Bill - Tip 의 상관관계")
#
# plt.show()

#상관관계 히트맵으로 만들기
num_cols = ["total_bill","tip","size"]
x=df[num_cols].corr()
print(x)