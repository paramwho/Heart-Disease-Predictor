import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


#read the cleaned csv prepared in project phase 1
df2 = pd.read_csv(r"hypertension_clean.csv")
print("Initial Data:")
print(df2.head(3))

#Convert the columns into required data type for model implementation
df2["35-64"]=df2["Age"]
df2["35-64"]=df2["35-64"].str.replace('35-64', '1')
mask=df2["35-64"]!="1"
df2.loc[mask, "35-64"]="0"
max_x = df2.loc[df2['Data_Value'].idxmax()]
df2["65+"]=df2["Age"]
df2["65+"]=df2["65+"].str.replace('65+', '1')
mask=df2["65+"]!="1"
df2.loc[mask, "65+"]="0"
df2["O"]=df2["Sex"]
df2["O"]=df2["O"].str.replace('O', '1')
mask=df2["O"]!="1"
df2.loc[mask, "O"]="0"
df2["M"]=df2["Sex"]
df2["M"]=df2["M"].str.replace('M', '1')
mask=df2["M"]!="1"
df2.loc[mask, "M"]="0"
df2["F"]=df2["Sex"]
df2["F"]=df2["F"].str.replace('F', '1')
mask=df2["F"]!="1"
df2.loc[mask, "F"]="0"

print("Final data to be used for machine learning model:")
print(df2.head(3))


#Drop columns which do have text type so that our models can work with it
X=df2.drop('Data_Value', axis=1)
X=X.drop('LocationAbbr', axis=1)
X=X.drop('LocationDesc', axis=1)
X=X.drop('Ethnicity', axis=1)
X=X.drop('Sex', axis=1)
X=X.drop('Age', axis=1)
print("This is X:")
print(X.head(3))

Y=df2['Data_Value']
# apply normalization techniques on Y
Y=(Y-Y.min())/(Y.max()-Y.min())
print("This is Y:")
print(Y.head(3))


#Split training and test data:
X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.3, random_state=101)

#Linear regression start
model=LinearRegression()
model.fit(X_train, Y_train)
prediction=model.predict(X_test)


print("Linear Regression metrics: ")
# Since Y_test and prediction are the true and predicted values, respectively
r2 = r2_score(Y_test, prediction)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)
print("r2_score:", r2)
print("MAE:", mae)
print("MSE:", mse)

plt.plot(Y_test, prediction, ".",color="blue")
plt.xlabel('Y_test')
plt.ylabel('prediction')
plt.title('Linear Regression plot of test data vs prediction')
plt.xticks(())
plt.yticks(())
plt.show()

