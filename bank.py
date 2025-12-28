import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

data = pd.read_csv("bank.csv", sep = ";")

print(data.head())

le = LabelEncoder()
for column in data.columns:
    data[column] = le.fit_transform(data[column])

X = data.iloc[:,:-1]
Y = data["y"]

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 45)

tree = DecisionTreeClassifier()
tree.fit(x_train, y_train)
prediction = tree.predict(x_test)

print(accuracy_score(y_test, prediction))

metrics = confusion_matrix(y_test, prediction)
plt.figure(figsize = (6,4))
sns.heatmap(metrics, annot = True)
plt.title("Confusion matrix")
plt.xlabel("Prediction")
plt.ylabel("Real value")
plt.show()