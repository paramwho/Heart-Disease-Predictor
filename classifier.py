import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_curve, auc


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

mediann=df2['Data_Value'].median()
df2['Classifier_Data_Value']=(df2['Data_Value']> mediann).astype(int)
Y=df2['Classifier_Data_Value']
print("This is Y:")
print(Y.head(3))



#Split training and test data:
X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.3, random_state=101)





#Decision Tree Classifier starts
clf = DecisionTreeClassifier()
clf.fit(X_train, Y_train)
prediction = clf.predict(X_test)

print("")
print("Decision Tree Classifier metrics: ")
accuracy = accuracy_score(Y_test, prediction)
precision = precision_score(Y_test, prediction)
recall = recall_score(Y_test, prediction)
f1 = f1_score(Y_test, prediction)
conf_matrix = confusion_matrix(Y_test, prediction)
fpr, tpr, _ = roc_curve(Y_test, prediction)
roc_auc = auc(fpr, tpr)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:",conf_matrix)
print("ROC AUC:", roc_auc)
print("MAE:", mae)
print("MSE:", mse)





#Random Forest Classifier 
clf = RandomForestClassifier()
clf.fit(X_train, Y_train)
prediction = clf.predict(X_test)

print("")
print("Random Forest Classifier metrics: ")
accuracy = accuracy_score(Y_test, prediction)
precision = precision_score(Y_test, prediction)
recall = recall_score(Y_test, prediction)
f1 = f1_score(Y_test, prediction)
conf_matrix = confusion_matrix(Y_test, prediction)
fpr, tpr, _ = roc_curve(Y_test, prediction)
roc_auc = auc(fpr, tpr)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:",conf_matrix)
print("ROC AUC:", roc_auc)
print("MAE:", mae)
print("MSE:", mse)





#Gradient Boosting Classifier
clf = GradientBoostingClassifier()
clf.fit(X_train, Y_train)
prediction = clf.predict(X_test)

print("")
print("Gradient Boosting Classifier metrics: ")
accuracy = accuracy_score(Y_test, prediction)
precision = precision_score(Y_test, prediction)
recall = recall_score(Y_test, prediction)
f1 = f1_score(Y_test, prediction)
conf_matrix = confusion_matrix(Y_test, prediction)
fpr, tpr, _ = roc_curve(Y_test, prediction)
roc_auc = auc(fpr, tpr)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:",conf_matrix)
print("ROC AUC:", roc_auc)
print("MAE:", mae)
print("MSE:", mse)





#Logistic Regression Classifier 
clf = LogisticRegression(solver='lbfgs', max_iter=10000)
clf.fit(X_train, Y_train)
prediction = clf.predict(X_test)

print("")
print("Logistic Regression metrics: ")
accuracy = accuracy_score(Y_test, prediction)
precision = precision_score(Y_test, prediction)
recall = recall_score(Y_test, prediction)
f1 = f1_score(Y_test, prediction)
conf_matrix = confusion_matrix(Y_test, prediction)
fpr, tpr, _ = roc_curve(Y_test, prediction)
roc_auc = auc(fpr, tpr)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:",conf_matrix)
print("ROC AUC:", roc_auc)
print("MAE:", mae)
print("MSE:", mse)





#Naive Bayes
clf = GaussianNB()
clf.fit(X_train, Y_train)
prediction = clf.predict(X_test)

print("")
print("Naive Bayes metrics: ")
accuracy = accuracy_score(Y_test, prediction)
precision = precision_score(Y_test, prediction)
recall = recall_score(Y_test, prediction)
f1 = f1_score(Y_test, prediction)
conf_matrix = confusion_matrix(Y_test, prediction)
fpr, tpr, _ = roc_curve(Y_test, prediction)
roc_auc = auc(fpr, tpr)
mae = mean_absolute_error(Y_test, prediction)
mse = mean_squared_error(Y_test, prediction)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:",conf_matrix)
print("ROC AUC:", roc_auc)
print("MAE:", mae)
print("MSE:", mse)