#-------------------------------------------------------------------------
# AUTHOR: Arianna Tarki
# FILENAME: naive_bayes.py
# SPECIFICATION: Using naive-bayes classification, this program will
# will read the file weather_training.csv (training set) and output the 
# classification of each of the 10 instances from the file 
# weather_test (test set) if the classification confidence is >= 0.75
# FOR: CS 4210- Assignment #2
# TIME SPENT: ~1 hr
#-----------------------------------------------------------*/

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

X = []
Y = []

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3
for data in dbTraining:

    outlook = data[1]
    temperature = data[2]
    humidity = data[3]
    wind = data[4]

    if outlook == "Sunny":
        outlook = 1
    elif outlook == "Overcast":
        outlook = 2
    else:
        outlook = 3

    if temperature == "Hot":
        temperature = 1
    elif temperature == "Mild":
        temperature = 2
    else:
        temperature = 3

    if humidity == "High":
        humidity = 1
    else:
        humidity = 2

    if wind == "Weak":
        wind = 1
    else:
        wind = 2

    X.append([outlook, temperature, humidity, wind])

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2
    label = data[5]

    if label == "Yes":
        Y.append(1)
    else:
        Y.append(2)

#Fitting the naive bayes to the data using smoothing
clf = GaussianNB()
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header of the solution
print(f"{'Day':<6}{'Outlook':<10}{'Temperature':<12}{'Humidity':<10}{'Wind':<8}{'PlayTennis':<12}{'Confidence':<10}")

#Use your test samples to make probabilistic predictions
for data in dbTest:

    outlook = data[1]
    temperature = data[2]
    humidity = data[3]
    wind = data[4]

    original_outlook = outlook
    original_temperature = temperature
    original_humidity = humidity
    original_wind = wind

    if outlook == "Sunny":
        outlook = 1
    elif outlook == "Overcast":
        outlook = 2
    else:
        outlook = 3

    if temperature == "Hot":
        temperature = 1
    elif temperature == "Mild":
        temperature = 2
    else:
        temperature = 3

    if humidity == "High":
        humidity = 1
    else:
        humidity = 2

    if wind == "Weak":
        wind = 1
    else:
        wind = 2

    probs = clf.predict_proba([[outlook, temperature, humidity, wind]])[0]

    predicted = probs.argmax()
    confidence = probs[predicted]

    if confidence >= 0.75:

        if predicted == 0:
            label = "Yes"
        else:
            label = "No"

        print(f"{data[0]:<6}{original_outlook:<10}{original_temperature:<12}{original_humidity:<10}{original_wind:<8}{label:<12}{confidence:<10.2f}")

#------------------------------- FINAL RESULTS -------------------------------------

# Day   Outlook   Temperature Humidity  Wind    PlayTennis  Confidence
# D1001 Sunny     Hot         High      Strong  No          0.90
# D1002 Sunny     Hot         Normal    Weak    Yes         0.82
# D1004 Overcast  Hot         High      Strong  No          0.77
# D1007 Rain      Mild        Normal    Strong  Yes         0.91