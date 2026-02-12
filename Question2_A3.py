from matplotlib.pyplot import title, boxplot
import pandas as pd

crime_dataframe=pd.read_csv("crime1.csv")

import matplotlib.pyplot as plt

plt.hist(crime_dataframe["ViolentCrimesPerPop"],edgecolor="blue",bins=8)
plt.title("A histogram showing the distribution of crime values.")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()

plt.boxplot(crime_dataframe["ViolentCrimesPerPop"])
plt.title("A box plot showing the distribution of crime values.")
plt.xlabel("Violent crimes per population")
plt.ylabel("The values of crimes commited")
plt.show()

#The histogram shows the most values of ViolentCrimesPerPop are concentrated
#on the lower end of the scale, with fewer observations at higher values.

#This suggests that most communities have relatively low violent crime rates.

#The box-plot shows that the median is closer to the lower quartile than the upper quartile.
#This indicates that the distribution is not symmetric

#the presence of points beyond the whiskers suggests potential outliers
#These outliers represent communities with unusually high violent crime rates.