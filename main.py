# Predict Close 

# Respect order of data

# Use and compare 2 models Linear Regression and KNN 

# for KNN multiple values of k must be tested 



import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
import numpy as np 
import matplotlib.pyplot as plt

dt = pd.read_csv("NFLX.csv")
print(dt)
dt["Date"] = pd.to_datetime(dt["Date"])
dt["Date"] = dt["Date"].map(pd.Timestamp.toordinal)

y = dt["Close"]
x = dt.drop("Close", axis=1)

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, train_size=0.8, shuffle=False)

model_Linear_Regression = LinearRegression()
model_Linear_Regression.fit(x_train, y_train)

Linear_pred = model_Linear_Regression.predict(x_test)

MAE = mean_absolute_error(y_test, Linear_pred)
mse = mean_squared_error(y_test, Linear_pred)
rmse = root_mean_squared_error(y_test, Linear_pred)
print("Linear regression R^2 score: ")
print( r2_score(y_test, Linear_pred)  )

# other metrics for LR
print(f"MAE : {MAE}" )
print(f"MSE : {mse}" )
print(f"RMSE : {rmse}" )

# Plot

plt.scatter(y_test, Linear_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")

plt.figure()
plt.scatter(x["Open"], y)
plt.xlabel("Open")
plt.ylabel("Closing")
plt.title(f"Open vs Closing price")

# KNN section

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
scores = []
for k in range(1,20):
    model_KNN = KNeighborsRegressor(n_neighbors=k)

    model_KNN.fit(x_train, y_train)

    KNN_pred = model_KNN.predict(x_test)

    print(f"KNN R^2 score for k= {k}: ")
    r2 = r2_score(y_test, KNN_pred)
    scores.append(r2)
    print(r2)


print(f"K= {scores.index(max(scores)) + 1}  \n r^2: {max(scores)}")
model_KNN = KNeighborsRegressor(n_neighbors=5)

model_KNN.fit(x_train, y_train)

KNN_pred = model_KNN.predict(x_test)

# other metrics for KNN
MAE = mean_absolute_error(y_test, KNN_pred)
mse = mean_squared_error(y_test, KNN_pred)
rmse = root_mean_squared_error(y_test, KNN_pred)
print(f"MAE : {MAE}" )
print(f"MSE : {mse}" )
print(f"RMSE : {rmse}" )

