# Movie Rating Prediction with Python

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score



data = pd.read_csv("movies.csv")





data = data.dropna()


le = LabelEncoder()

data['Genre'] = le.fit_transform(data['Genre'])
data['Director'] = le.fit_transform(data['Director'])
data['Actor1'] = le.fit_transform(data['Actor1'])
data['Actor2'] = le.fit_transform(data['Actor2'])
data['Actor3'] = le.fit_transform(data['Actor3'])



X = data[['Genre','Director','Actor1','Actor2','Actor3']]
y = data['Rating']



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = LinearRegression()
model.fit(X_train, y_train)



y_pred = model.predict(X_test)



mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)
