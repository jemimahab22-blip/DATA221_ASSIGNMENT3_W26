import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

kidney_disease_df=pd.read_csv("kidney_disease.csv")

kidney_disease_df=kidney_disease_df.dropna()#this drops the empty cells
label_vector_y=kidney_disease_df["classification"]
feature_matrix_X=kidney_disease_df.drop(columns=["classification"])#this helps to drop the column we do not need and keeps the rest in df form
feature_matrix_X=pd.get_dummies(feature_matrix_X,drop_first=True)

features_train,features_test,labels_train,label_test=train_test_split(
    feature_matrix_X,label_vector_y,test_size=0.3,random_state=30)

k_values=[1,3,5,7,9]
accuracies=[]
for neighbors in k_values:
    knn_model=KNeighborsClassifier(n_neighbors=neighbors)
    knn_model_trained=knn_model.fit(features_train,labels_train)
    prediction_labels = knn_model_trained.predict(features_test)
    accuracy=accuracy_score(label_test,prediction_labels)
    accuracies.append(accuracy)

accuracy_table=pd.DataFrame({
    "k value":k_values,
    "Accuracy":accuracies
})
print(accuracy_table)

#K determines how many neighboring data points are used to make a prediction
#and when k is small, the model relies on very few nearby data points, making it highly sensitive to noise in the data
#when k increases, the model considers more neighbors, producing smoother and general decision limits.
#with a very small k, the model memorizes the training data, causing it to fit noise and outliners instead of real patterns leading to poor performance of new data
#with large values of k, the model averages over many data points, including those that are far away and possibly from different classes
#this makes the model too simplistic and causes it to miss important local patterns in the dataset.

