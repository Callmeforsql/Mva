# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 17:34:17 2026

@author: Manny
"""
# K-Means clustering 

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data1 = pd.read_csv("mall_customer.csv")

data1 = data1.drop("CustomerID", axis=1)
data1["Gender"] = data1["Gender"].map({"Male": 0, "Female": 1})

print(data1.isnull().sum())

features1 = data1[["Annual Income (k$)", "Spending Score (1-100)"]]

scaler1 = StandardScaler()
scaled1 = scaler1.fit_transform(features1)

# Elbow Method
wcss1 = []
for k1 in range(1, 11):
    model1 = KMeans(n_clusters=k1)
    model1.fit(scaled1)
    wcss1.append(model1.inertia_)

plt.plot(range(1,11), wcss1)
plt.title("Elbow Method")
plt.show()

# Apply KMeans
kmeans1 = KMeans(n_clusters=5)
cluster1 = kmeans1.fit_predict(scaled1)

data1["Cluster"] = cluster1

plt.scatter(scaled1[:,0], scaled1[:,1], c=cluster1)
plt.scatter(kmeans1.cluster_centers_[:,0], kmeans1.cluster_centers_[:,1], color='red')
plt.show()


# Q9 - Logistic Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt

data9 = pd.read_csv("bank.csv")

data9 = pd.get_dummies(data9, drop_first=True)

X9 = data9.drop("y_yes", axis=1)
y9 = data9["y_yes"]

Xtr9, Xte9, ytr9, yte9 = train_test_split(X9, y9, test_size=0.2)

model9 = LogisticRegression(max_iter=1000)
model9.fit(Xtr9, ytr9)

pred9 = model9.predict(Xte9)

print(confusion_matrix(yte9, pred9))
print(classification_report(yte9, pred9))

prob9 = model9.predict_proba(Xte9)[:,1]

fpr9, tpr9, _ = roc_curve(yte9, prob9)
plt.plot(fpr9, tpr9)
plt.show()


#Graphical Analysis on the given Time Series data 
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose

data13 = pd.read_csv("sovenir.csv")

data13["month_year"] = pd.to_datetime(data13["month_year"])
data13.set_index("month_year", inplace=True)

plt.plot(data13["sales"])
plt.show()

# Moving Average
data13["SMA"] = data13["sales"].rolling(window=3).mean()

# Decomposition
decomp13 = seasonal_decompose(data13["sales"], model="additive")
decomp13.plot()
plt.show()

# ADF Test
adf13 = adfuller(data13["sales"])
print("ADF p-value:", adf13[1])

# KPSS Test
kpss13 = kpss(data13["sales"])
print("KPSS p-value:", kpss13[1])


#Q17 - Forecasting

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

df17 = pd.read_csv("StockDataset.csv")

df17["Date"] = pd.to_datetime(df17["Date"])
df17.set_index("Date", inplace=True)

model17 = ARIMA(df17["Close"], order=(1,1,1))
fit17 = model17.fit()

forecast17 = fit17.forecast(steps=100)

plt.plot(df17["Close"])
plt.plot(forecast17)
plt.show()

# Q2 - PCA

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

data2 = pd.read_csv("wine.csv")

X2 = data2.drop("target", axis=1)

scale2 = StandardScaler()
scaled2 = scale2.fit_transform(X2)

pca2 = PCA()
pca2.fit(scaled2)

variance2 = pca2.explained_variance_ratio_
print(variance2)

plt.plot(variance2)
plt.title("Scree Plot")
plt.show()

#Q3 - Multiple Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

data3 = pd.read_csv("Energy_data.csv")

data3 = pd.get_dummies(data3, drop_first=True)

X3 = data3.drop("Energy", axis=1)
y3 = data3["Energy"]

Xtrain3, Xtest3, ytrain3, ytest3 = train_test_split(X3, y3, test_size=0.2)

model3 = LinearRegression()
model3.fit(Xtrain3, ytrain3)

pred3 = model3.predict(Xtest3)

print("R2:", model3.score(Xtest3, ytest3))
print("MAE:", mean_absolute_error(ytest3, pred3))
print("RMSE:", mean_squared_error(ytest3, pred3, squared=False))

# Q4 - Cluster Analysis

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

data4 = pd.read_csv("mall_customer.csv")

feat4 = data4[["Annual Income (k$)", "Spending Score (1-100)"]]

scale4 = StandardScaler()
scaled4 = scale4.fit_transform(feat4)

wcss4 = []
for i4 in range(1, 11):
    km4 = KMeans(n_clusters=i4)
    km4.fit(scaled4)
    wcss4.append(km4.inertia_)

plt.plot(range(1,11), wcss4)
plt.show()

kmeans4 = KMeans(n_clusters=5)
clust4 = kmeans4.fit_predict(scaled4)

plt.scatter(scaled4[:,0], scaled4[:,1], c=clust4)
plt.show()


# Q17 - Forecasting

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

df17 = pd.read_csv("StockDataset.csv")

df17["Date"] = pd.to_datetime(df17["Date"])
df17.set_index("Date", inplace=True)

model17 = ARIMA(df17["Close"], order=(1,1,1))
fit17 = model17.fit()

forecast17 = fit17.forecast(steps=100)

plt.plot(df17["Close"])
plt.plot(forecast17)
plt.show()

# Q20 - AR Model

import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

df20 = pd.read_csv("StockDataset.csv")

df20["Date"] = pd.to_datetime(df20["Date"])
df20.set_index("Date", inplace=True)

model20 = AutoReg(df20["Close"], lags=3)
fit20 = model20.fit()

forecast20 = fit20.predict(start=len(df20), end=len(df20)+20)

print(forecast20)