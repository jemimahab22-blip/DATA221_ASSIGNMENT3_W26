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

knn_model=KNeighborsClassifier(n_neighbors=5)
knn_model_trained=knn_model.fit(features_train,labels_train)

#predicted values
predicted_labels=knn_model_trained.predict(features_test)
#confusion matrix
confusion_predictions= confusion_matrix(label_test,predicted_labels)
print(confusion_predictions)
#Accuracy
accuracy=accuracy_score(label_test,predicted_labels)
print(accuracy)
# Precision
precision_mark=precision_score(label_test,predicted_labels,pos_label="ckd")
print(precision_mark)
# Recall
recall_mark=recall_score(label_test,predicted_labels,pos_label="ckd")
print(recall_mark)
#F1_score
F1_mark=f1_score(label_test,predicted_labels,pos_label="ckd")
print(F1_mark)

#True Positive means the patients who have kidney disease and were
# correctly predicted as positive by the model
#True Negative means the patients without kidney disease who were
# correctly predicted by the model.
#False positive are patients who do not have kidney disease and were wrongly predicted by the model as having it.
#False negative are patients who have kidney disease and were incorrectly predicted by the model as not having it.
#Accuracy alone can be misleading since the confusion matrix can show many correct negatives
# while still having high number of false negatives.
#Recall is the most important metric when missing kidney disease
# cases is serious because it focuses on minimizing false negatives.