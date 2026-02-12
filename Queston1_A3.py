import pandas as pd
import numpy

crime_dataframe=pd.read_csv("crime1.csv")

mean_ViolentCrimesPerPop=numpy.mean(crime_dataframe["ViolentCrimesPerPop"])
print("The mean Violent Crimes Per Pop is: ",mean_ViolentCrimesPerPop)

median_ViolentCrimesPerPop=numpy.median(crime_dataframe["ViolentCrimesPerPop"])
print("Median Violent Crimes Per Pop is: ", median_ViolentCrimesPerPop)

standard_deviation_ViolentCrimesPerPop=numpy.std(crime_dataframe["ViolentCrimesPerPop"])
print("The standard deviation of ViolentCrimesPerPop is: ",standard_deviation_ViolentCrimesPerPop)

minimum_value_of_Crimes=numpy.min(crime_dataframe["ViolentCrimesPerPop"])
print("The lowest value of crimes is: ",minimum_value_of_Crimes)

maximum_values_of_crimes=numpy.max(crime_dataframe["ViolentCrimesPerPop"])
print("The highest number of crimes is: ",maximum_values_of_crimes)

#The distribution looks skewed since the mean is greater than the median,
# this indicates the presence of relatively large values that pull the mean to the right
# while the median remains less affected.

#The mean is affected because it incorporates all observations,
#so larger values increase the overall average, whereas the median depends
#only on the middle observation and is therefore resistant to extreme values.