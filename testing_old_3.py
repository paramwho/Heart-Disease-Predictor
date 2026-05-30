import io
import pandas as pd
import numpy as np
from decimal import Decimal
#df2 = pd.read_csv(io.BytesIO(['/home/param/Downloads/test/hypertension.csv']))
df2 = pd.read_csv(r"/home/param/Downloads/test/hypertension.csv")
print(len(df2))
print(df2.dtypes)
#add noise - duplicate rows

#add noise high confidence < low confidence

print("Number of rows after adding noise = "+len(df2))
print("Data Cleaning")
print("1. Drop duplicates")
df2=df2.drop_duplicates() #Removing duplicates as step 1
print("Number of rows after removing duplicate values = "+len(df2))
print("The following is the value count for a few columns")
print ("Value count of StratificationCategory1 "+df2["StratificationCategory1"].value_counts())
print ("Value count of StratificationCategory2 "+df2["StratificationCategory2"].value_counts())
print ("Value count of StratificationCategory3 "+df2["StratificationCategory3"].value_counts())
print ("Value count of TopicID "+df2["TopicID"].value_counts())
print ("Value count of DataSource "+df2["DataSource"].value_counts())
print ("Value count of GeographicLevel "+df2["GeographicLevel"].value_counts())
print("Total number of rows in the dataframe = "+len(df2.columns))
print("Therefore we don't need these columns since there's just one value in all the rows")
print("2. Drop redundant columns")
df2=df2.drop(columns=["StratificationCategory1", "StratificationCategory2", "StratificationCategory3","TopicID","DataSource","GeographicLevel"]) #Removing column step 2, removing redundant columns
print("3. Rename Columns")
df2.rename(columns = {'Stratification1':'Age'}, inplace = True) #Rename the column names Step 3
df2.rename(columns = {'Stratification2':'Ethnicity'}, inplace = True)
df2.rename(columns = {'Stratification3':'Sex'}, inplace = True)
print(df2.dtypes)
print(len(df2.columns))
print("4. Changing column data to integer format")
df2["Age"]=df2["Age"].str.split(" ").str[1] #Step 4. Changing data to integer format
n=df2.head(10)
print(n)
print (df2["Age"].value_counts())
print("Before Change")
print(df2.iloc[1])
#print (df2["Confidence_limit_Low"].value_counts())
print("After Change")
print(df2.iloc[1])
#print (df2["Confidence_limit_Low"].value_counts())
print (df2["Sex"].value_counts())
print("5. Normalizing column data")
df2["Sex"]=df2["Sex"].str.replace('Overall', 'O') #Step 5 normalizing the data in column
df2["Sex"]=df2["Sex"].str.replace('Male', 'M')
df2["Sex"]=df2["Sex"].str.replace('Female', 'F')
print (df2["Sex"].value_counts())
n=df2.head(10)
print(n)
print(len(df2))
print (df2["Data_Value_Unit"].value_counts())
df2["Data_Value_Unit"]=df2["Data_Value_Unit"].replace('%', np.NaN) 
print (df2["Data_Value_Unit"].value_counts())
print("6. Removing unwanted rows for better modeling")
df2.dropna(subset="Data_Value", inplace=True) #Step 6. Replacing % with NaN and droping those rows
df2.dropna(subset="Data_Value_Unit", inplace=True) 
df2.to_csv('/home/param/Downloads/test/hypertension_clean.csv')
print("After processing some new redundant data sets are found so removing them as well: Can we count this as step 7?")
df2=df2.drop(columns=["Data_Value_Unit", "Data_Value_Type", "Topic","Class","Data_Value_Footnote","Data_Value_Footnote_Symbol"]) #Removing column step 7, removing redundant columns
print("7. Reordering Index")
df2 = df2.reset_index(drop=True)
print(len(df2))
print("8. Remove outliers")
Q1 = df2["Data_Value"].quantile(0.25)
Q3 = df2["Data_Value"].quantile(0.75)
IQR = Q3-Q1
outliers = (df2["Data_Value"]<Q1 - 1.5*IQR) | (df2["Data_Value"]>Q3 + 1.5*IQR)
df2 = df2[~outliers]
print(len(df2))

print("9. Conduct consistency check between the related variables Confidence_limit_high and Confidence_limit_low")
inconsistent_data = df2["Confidence_limit_Low"] > df2["Confidence_limit_High"]
df2 = df2[~inconsistent_data]

print("10. Normalize Text column into multiple binary value columns")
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

df2=df2.drop(columns=["Ethnicity"])

# df2['Data_Value'] = df2['Data_Value'].apply('{:.1f}'.format)
# df2.to_csv(float_format="%.1f")
n=df2.head(10)
print(n)
df2.to_csv('/home/param/Downloads/test/hypertension_clean.csv')
print(len(df2))
