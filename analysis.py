import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
df2 = pd.read_csv(r"hypertension_clean.csv")
#1. Plotting of the gender demographic in our data set via a pie chart
df2['Sex'].value_counts().plot(kind="pie", autopct="%.2f")
plt.show()
#2. Plotting the age and Ethnicity demographic in our data set via bar graph
plt.hist(df2['Age'])
plt.show()
plt.hist(df2['Ethnicity'])
plt.show()
#3. Plotting the data value of cardiovascular diseases per 100,000 vs the year in our data set via box plot
df2.boxplot(by='Year', column=['Data_Value'])
plt.show()
#4. Plotting Confidence Interval against the data value of cardiovascular diseases per 100,000 people via a scatter plot
sns.scatterplot(x="Data_Value", y="Confidence_Interval", data=df2)
plt.show()
#5. Plotting Gender against the data value of cardiovascular diseases per 100,000 people via a distplot
sns.distplot(df2[df2['Sex']== 'O']['Data_Value'],hist = False, color = "black",label="Overall")
sns.distplot(df2[df2['Sex']== 'M']['Data_Value'],hist = False, color = "blue",label="Male")
sns.distplot(df2[df2['Sex']== 'F']['Data_Value'],hist = False, color = "red",label="Female")
plt.legend()
plt.show()
#6. Plotting Ethnicity against various demographics via a cluster map
sns.clustermap(pd.crosstab(df2['Ethnicity'], df2['LocationAbbr']))
plt.show()
#7.	Plotting location data against the US map using plotly
fig = px.scatter_geo(df2,lat='Y_lat',lon='X_long', hover_name="LocationAbbr")
fig.update_layout(title = 'usa', title_x=0.5)
fig = px.scatter_mapbox(df2, lat="Y_lat", lon="X_long", hover_name="Ethnicity", 
                        color_discrete_sequence=["fuchsia"], zoom=3, height=1000)
fig.update_layout(mapbox_style="open-street-map")
fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
fig.show()
#8. Plotting Ethnicity against the data value of cardiovascular diseases per 100,000 people via a Violinplot
sns.violinplot(x='Ethnicity', y='Data_Value', data=df2, inner='stick')
plt.show()
#9. Plotting Age against the Ethnicity via a heatgraph
sns.heatmap(pd.crosstab(df2['Ethnicity'], df2['Age']))
plt.show()
#10. Plotting Confidence interval against the Longitude and Latitude via a 3d graph
fig = plt.figure()
ax = plt.axes(projection='3d')
x=df2['X_long']
y=df2['Y_lat']
z=df2['Confidence_Interval']
ax.plot3D(x, y, z, 'green')
plt.show()