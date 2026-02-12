import pandas as pd
from sklearn.model_selection import train_test_split

kidney_disease_df=pd.read_csv("kidney_disease.csv")

feature_matrix_X=kidney_disease_df.drop(columns=["classification"])#this helps to drop the column we do not need and keeps the rest in df form

label_vector_y=kidney_disease_df["classification"]

features_train,features_test,labels_train,labels_test=train_test_split(feature_matrix_X,label_vector_y,test_size=0.3,random_state=30)

#why we shouldn't train and test models of the same datasets?
#When a model trains, it memorizes patterns in the training data and when it is tested,
#the model will perform very well but will not pass on unseen data. Which becomes useless.
#Without a separate test set, we have no way to know how the model works in real world.
#Overfitting looks like a success when the data is trained and tested but this is not accurate in the real world modela
#We can look the ability to compare models fairly.

#what the purpose of testing is
#Inorder to evaluate how well the models(datasets) perform on unseen, new data

