import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
#scikit is a general libray used for machine learning provides set of modules for machine learning, concepts like functions for preprocessing, missing values, training testing split,etc
df = pd.read_csv("iris (2).csv")
#verify that data has been imported

print(df.head())
print(df.info())
#data preprocessing
df["species"] = df["species"].replace({"setosa":0,"versicolor":1,"virginica":2})
#data analysis, and plotting between petal length versus species
"""plt.subplot(2,2,1)
plt.scatter(df["petal_length"],df["species"],label = 'Petal length versus Species',color = 'red',marker='o',s=10)
plt.subplot(2,2,2)
plt.scatter(df["petal_width"],df["species"],label = 'Petal width versus Species',color = 'blue',marker='o',s=10)
plt.subplot(2,2,3)
plt.scatter(df["sepal_length"],df["species"],label = 'Sepal length versus Species',color = 'purple',marker='o',s=10)
plt.subplot(2,2,4)
plt.scatter(df["sepal_width"],df["species"],label = 'Sepal Width versus Species',color = 'green',marker='o',s=10)
plt.show()"""
#output
Y = df["species"]
#input, axis = 1 means drop columns, axis = 0 means drop the row
X = df.drop("species",axis=1)
print(X.head())
#splitting data into training and testing
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

q = DecisionTreeClassifier(max_depth=3, random_state=1)
q.fit(X_train,Y_train)
predictions = q.predict(X_test)
print("Acuraccy",metrics.accuracy_score(predictions,Y_test) )