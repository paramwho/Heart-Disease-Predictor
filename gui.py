from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
from tkinter import *
from tkinter import filedialog 
from tkinter import messagebox 
import webbrowser
import numpy as np
import io
root = Tk()
# def transformer():

def download_template():
    # header = ['Year', 'Age', 'Ethnicity', 'Sex', 'Longitude', 'Latitude']
    # template_data = ['Year', 'Age', 'Ethnicity', 'Sex', 'Longitude', 'Latitude']
    # df_template = pd.DataFrame(template_data)
    # df_template.columns=header
    file_path = "/home/param/Documents/gitloc/Data_very_much_intensive_computing/test/Template.xlsx"  # Replace with the actual file path
    webbrowser.open(file_path)
    messagebox.showinfo("Template Downloaded", "Template xlsx file has been downloaded as Template.xlsx.")
def UploadAction(event=None):
    # filename = filedialog.askopenfilename(filetypes=[("Excel files", "*.xlsx")])
    filename = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    print('Selected:', filename)
    if filename:
        # dfUploaded = pd.read_excel(filename)
        dfUploaded = pd.read_csv(filename)
        # print("done_reading")
        lbl1 = Label(root, text = "Reading Completed")
        # lbl2 = Label(root, text = dfUploaded.to_string())
        # print("done_reading and done_writing")
        lbl2= Label(root, text= "Analyzing...")
        lbl1.pack()
        lbl2.pack()
        df2=Cleann(dfUploaded)
        print("Cleaning Completed")
        print("Creating Model...")
        Modell(df2)
        # transformer(dfUploaded)
# def clicked():
#     lbl.configure(text = "I just got clicked") #You can use it for upload

def Cleann(dfUploaded):
    df2=dfUploaded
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
    return df2

def Modell(df2):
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


root.title("Heart Data")
root.geometry('1200x600')
lbl = Label(root, text = "Upload your Dataset")
lbl.pack()
button = Button(root, text='Open', command=UploadAction)
button.pack()
button1= Button(root, text='Download', command=download_template)
button1.pack()

# btn = tk.Button(root, text = "Click me" ,
#              fg = "red", command=clicked)
# btn.grid(column=1, row=0)
root.mainloop()
