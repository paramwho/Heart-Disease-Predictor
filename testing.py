import io
import pandas as pd
import numpy as np

#df2 = pd.read_csv(io.BytesIO(['/home/param/Downloads/test/hypertension.csv']))
df2 = pd.read_csv(r"hypertension.csv")
print(len(df2))
print(df2.dtypes)

#add noise - duplicate rows
alternate_rows = df2.iloc[::1000]
df2 = pd.concat([df2, alternate_rows])
print(len(df2))
#add noise high confidence = 0
alternate_rows2 = df2.iloc[::1500]
mask2=alternate_rows2["Confidence_limit_High"]!=0
alternate_rows2.loc[mask2, "Confidence_limit_High"]=0
df2 = pd.concat([df2, alternate_rows2])
print(alternate_rows2[['Confidence_limit_High', 'Confidence_limit_Low']])

print("")
print("Number of rows after adding noise = "+str(len(df2)))
print("Data Cleaning Steps: ")
print("1. Drop duplicates")
df2=df2.drop_duplicates() #Removing duplicates as step 1
print("Number of rows after removing duplicate values = "+str(len(df2)))

print("")
print("2. Drop redundant columns")
print("The following is the value count for a few columns")
print ("Value count of StratificationCategory1 "+str(df2["StratificationCategory1"].value_counts()))
print ("Value count of StratificationCategory2 "+str(df2["StratificationCategory2"].value_counts()))
print ("Value count of StratificationCategory3 "+str(df2["StratificationCategory3"].value_counts()))
print ("Value count of TopicID "+str(df2["TopicID"].value_counts()))
print ("Value count of DataSource "+str(df2["DataSource"].value_counts()))
print ("Value count of GeographicLevel "+str(df2["GeographicLevel"].value_counts()))
print("Total number of rows in the dataframe = "+str(len(df2.columns)))
print("Therefore we don't need these columns since there's just one value in all the rows")
df2=df2.drop(columns=["StratificationCategory1", "StratificationCategory2", "StratificationCategory3","TopicID","DataSource","GeographicLevel"]) #Removing column step 2, removing redundant columns

print("")
print("3. Rename Columns")
#Rename the columns Stratification1, Stratification2, Stratification3 such that the data makes sense
df2.rename(columns = {'Stratification1':'Age'}, inplace = True) 
df2.rename(columns = {'Stratification2':'Ethnicity'}, inplace = True)
df2.rename(columns = {'Stratification3':'Sex'}, inplace = True)
print(df2.dtypes)
print(len(df2.columns))

print("")
print("4. Changing column data to integer format")
#Column age has text value which can be problematic for EDA
print("Before Change")
print (df2["Age"].value_counts())
df2["Age"]=df2["Age"].str.split(" ").str[1] 
#print (df2["Confidence_limit_Low"].value_counts())
print("After Change")
print (df2["Age"].value_counts())

print("")
print("5. Normalizing column data")
#Step 5 normalizing the data in the column Sex
df2["Sex"]=df2["Sex"].str.replace('Overall', 'O') #Step 5 normalizing the data in column
df2["Sex"]=df2["Sex"].str.replace('Male', 'M')
df2["Sex"]=df2["Sex"].str.replace('Female', 'F')
print (df2["Sex"].value_counts())

print("")
print("6. Removing unwanted rows for better modeling")
#We have almost 1,000,000 of which almost 500,000 have no data value thus inserting those values can lead to heavily biased data Thus we are dropping such values
print("Number of rows before drop = "+str(len(df2)))
#Replacing % with NaN in Data_Value_Unit and dropping those rows since they have data for a given range rather than particular data for Ethnicity, gender, etc. and thus cannot be used directly in modelling
df2["Data_Value_Unit"]=df2["Data_Value_Unit"].replace('%', np.NaN) 
print (df2["Data_Value_Unit"].value_counts())
df2.dropna(subset="Data_Value", inplace=True) 
df2.dropna(subset="Data_Value_Unit", inplace=True) 
print("Number of rows after drop = "+str(len(df2)))
#After processing some new redundant columns are found so removing them as well
df2=df2.drop(columns=["Data_Value_Unit", "Data_Value_Type", "Topic","Class","Data_Value_Footnote","Data_Value_Footnote_Symbol"])

print("")
print("7. Remove outliers")
print("Number of rows before removing outliers = "+str(len(df2)))
Q1 = df2["Data_Value"].quantile(0.25)
Q3 = df2["Data_Value"].quantile(0.75)
IQR = Q3-Q1
outliers = (df2["Data_Value"]<Q1 - 1.5*IQR) | (df2["Data_Value"]>Q3 + 1.5*IQR)
df2 = df2[~outliers]
print("Number of rows after removing outliers = "+str(len(df2)))

print("")
print("8. Conduct consistency check between the related variables Confidence_limit_high and Confidence_limit_low")
print("Number of rows before removing inconsistency = "+str(len(df2)))
inconsistent_data = df2["Confidence_limit_Low"] > df2["Confidence_limit_High"]
df2 = df2[~inconsistent_data]
print("Number of rows after removing inconsistency = "+str(len(df2)))

print("")
print("9. Reordering Index")
print("Before Reorder")
n=df2.head(10)
print(n)
df2 = df2.reset_index(drop=True)
print("After Reorder")
n=df2.head(10)
print(n)

print("")
print("10. Normalize Text column into multiple binary value columns for use in models like SVM")
n=df2.head(10)
print(n)
df2["Overall"]=df2["Ethnicity"]
df2["Overall"]=df2["Overall"].str.replace('Overall', '1')
mask=df2["Overall"]!="1"
df2.loc[mask, "Overall"]="0"

df2["American Indian and Alaska Native"]=df2["Ethnicity"]
df2["American Indian and Alaska Native"]=df2["American Indian and Alaska Native"].str.replace('American Indian and Alaska Native', '1')
mask=df2["American Indian and Alaska Native"]!="1"
df2.loc[mask, "American Indian and Alaska Native"]="0"

df2["Asian and Pacific Islander"]=df2["Ethnicity"]
df2["Asian and Pacific Islander"]=df2["Asian and Pacific Islander"].str.replace('Asian and Pacific Islander', '1')
mask=df2["Asian and Pacific Islander"]!="1"
df2.loc[mask, "Asian and Pacific Islander"]="0"

df2["Black"]=df2["Ethnicity"]
df2["Black"]=df2["Black"].str.replace('Black', '1')
mask=df2["Black"]!="1"
df2.loc[mask, "Black"]="0"

df2["Hispanic"]=df2["Ethnicity"]
df2["Hispanic"]=df2["Hispanic"].str.replace('Hispanic', '1')
mask=df2["Hispanic"]!="1"
df2.loc[mask, "Hispanic"]="0"


df2["White"]=df2["Ethnicity"]
df2["White"]=df2["White"].str.replace('White', '1')
mask=df2["White"]!="1"
df2.loc[mask, "White"]="0"
n=df2.head(10)
print(n)

print("")
print("11. Addition of Confidence Interval")
df2['Confidence_Interval']=df2['Confidence_limit_High']-df2['Confidence_limit_Low']
n=df2.head(10)
print(n)

df2.to_csv('hypertension_clean.csv')
