#-------------------------------------------------------------------------
# AUTHOR: Arianna Tarki
# FILENAME: decision_tree_2.py
# SPECIFICATION: This program is meant to train, test, and output the
# performance of the 3 models created by using each training set on the test set provided
# (contact_lens_test.csv). Process is repeated 10 times for each model,
# choosing the average accuracy as the final classification performance of each model.
# FOR: CS 4210- Assignment #2
# TIME SPENT: ~3 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []
    accuracy = []

    #Reading the training data in a csv file using pandas
    df_train = pd.read_csv(ds)
    for _, row in df_train.iterrows():
        dbTraining.append(row.tolist())

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    for data in dbTraining:

        age = data[0]
        spectacle = data[1]
        astigmatism = data[2]
        tear = data[3]

        if age == "Young":
            age = 1
        elif age == "Prepresbyopic":
            age = 2
        else:
            age = 3

        if spectacle == "Myope":
            spectacle = 1
        else:
            spectacle = 2

        if astigmatism == "Yes":
            astigmatism = 1
        else:
            astigmatism = 2

        if tear == "Reduced":
            tear = 1
        else:
            tear = 2

        X.append([age, spectacle, astigmatism, tear])

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
        label = data[4]

        if label == "Yes":
            Y.append(1)
        else:
            Y.append(2)

    #Loop your training and test tasks 10 times here
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5)
        clf.fit(X, Y)

        correct = 0
        total = 0

        #Read the test data and add this data to dbTest
        for data in dbTest:
           #Transform the features of the test instances to numbers following the same strategy done during training,
           #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
           #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
           
           age = data[0]
           spectacle = data[1]
           astigmatism = data[2]
           tear = data[3]

           if age == "Young":
               age = 1
           elif age == "Prepresbyopic":
               age = 2
           else:
               age = 3

           if spectacle == "Myope":
               spectacle = 1
           else:
               spectacle = 2

           if astigmatism == "Yes":
               astigmatism = 1
           else:
               astigmatism = 2

           if tear == "Reduced":
               tear = 1
           else:
               tear = 2

           class_predicted = clf.predict([[age, spectacle, astigmatism, tear]])[0]

           #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
           true_label = data[4]

           if true_label == "Yes":
               true_label = 1
           else:
               true_label = 2

           if class_predicted == true_label:
               correct += 1

           total += 1

        probability = correct / total
        accuracy.append(probability)

    #Find the average of this model during the 10 runs (training and test set)
    avg_accuracy = sum(accuracy) / len(accuracy)

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    print("final accuracy when training on", ds + ":", avg_accuracy)

# -------------------- FINAL RESULTS -------------------------
# final accuracy when training on contact_lens_training_1.csv: 0.5
# final accuracy when training on contact_lens_training_2.csv: 0.75
# final accuracy when training on contact_lens_training_3.csv: 0.875

