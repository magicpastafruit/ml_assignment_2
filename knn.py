#-------------------------------------------------------------------------
# AUTHOR: Arianna Tarki
# FILENAME: knn.py
# SPECIFICATION: Using KNN classification, the program will compute the LOO-CV error rate for a 1NN 
# classifier on the spam/ham classification task
# FOR: CS 4210- Assignment #2
# TIME SPENT: ~2 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

errors = 0

#Loop your data to allow each instance to be your test set
for i in range(len(db)):

    X = []
    Y = []

    #Add the training features to the 20D array X removing the instance that will be used for testing
    for j in range(len(db)):
        if j != i:
            features = [float(x) for x in db[j][0:20]]
            X.append(features)

    #Transform the original training classes to numbers and add them to vector Y
    for j in range(len(db)):
        if j != i:
            label = db[j][20]

            if label == "spam":
                Y.append(1)
            else:
                Y.append(0)

    #Store the test sample
    testSample = [float(x) for x in db[i][0:20]]

    #Fitting the knn to the data using k = 1 and Euclidean distance
    clf = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
    clf.fit(X, Y)

    #Prediction
    class_predicted = clf.predict([testSample])[0]

    #True label
    true_label = 1 if db[i][20] == "spam" else 0

    #Compare prediction with true label
    if class_predicted != true_label:
        errors += 1

#Print the error rate
error_rate = errors / len(db)
print("Error rate:", error_rate)






