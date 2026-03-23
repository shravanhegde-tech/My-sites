import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#data preprocess and collection
    #loading dataset into pandas dataframe
sonar_data=pd.read_csv(r'C:\Users\shrav\OneDrive\Desktop\project purpose\sonar.csv\sonar.all-data',header=None)  #here why we are using header=None because in sonar.csv file for that data their is no header names for each rows and colummns
    #and here we used r(raw string to ignore escape sequences)-->unicodeescape error.

print(sonar_data.head())  #to print first 5 rows of the dataset
print(sonar_data.shape)  #to print number of rows and columns in the dataset
print(sonar_data.describe())  #to get statistical measures of the data

print(sonar_data[60].value_counts()) #to find how many rock and how many mines in dataset and (60 is column number)
print(sonar_data.groupby(60).mean())  #to find mean of each column for rock and mines

X=sonar_data.drop(columns=60,axis=0)   #seperating data and labels(rock and mine)
Y=sonar_data[60]    #here in x we are droping 60th columns and adding it into y because 60th column is our label column which contains rock and mine data. so we are seperating data and labels.
print(X)
print(Y)

#x_train is traing data and x_test is testing data and y_train is training labels and y_test is testing labels
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.1,stratify=Y,random_state=1) #test_size=0.1 means we need 10% of data to test data and 90% of data to train data
             #stratify=Y means split data into rock and mine in same ratio  #random_state=1 means data will be split in same way everytime we run the code

print(X.shape,X_train.shape,X_test.shape)

#MODEL TRAING -->LOGISTIC REGRESSION MODEL
model=LogisticRegression()
model.fit(X_train,Y_train)  #training the logistic regression model with training data

#MODEL EVALUATION
   #finding accuracy of our model on traing data
X_train_prediction=model.predict(X_train)  #predicting the labels for training data
traing_data_accuracy=accuracy_score(X_train_prediction,Y_train)   #x_train is predicted data and y_train is ectual label (rock or mine)

print("accuraccy on traing data",traing_data_accuracy)


#which model had never seen this data
#accuracy on testing data
X_test_prediction=model.predict(X_test)  #predicting the labels for testing data
testing_data_accuracy=accuracy_score(X_test_prediction,Y_test)   #x_test is predicted data and y_test is actual label (rock or mine)

print("accuraccy on testing data",testing_data_accuracy)


#makeing PREDICTIVE SYSTEM
#predicting either rock or mine 
input_data=(0.0262,1.0502,0.1099,0.1083,0.0974,0.2280,0.2431,0.3771,0.5598,0.6194,0.6333,0.7060,0.5544,0.5320,0.6479,0.6931,0.6759,0.7551,0.8929,0.8619,0.7974,0.6737,0.4293,0.3648,0.5331,0.2413,0.5070,0.8533,0.6036,0.8514,0.8512,0.5045,0.1862,0.2709,0.4232,0.3043,0.6116,0.6756,0.5375,0.4719,0.4647,0.2587,0.2129,0.2222,0.2111,0.0176,0.1348,0.0744,0.0130,0.0106,0.0033,0.0232,0.0166,0.0095,0.0180,0.0244,0.0316,0.0164,0.0095,0.0078)    #printng random examples

#input_data is in list now so
#changing data to numpy array
i_p_data=np.asarray(input_data)

#reshaping the data because we are predicting for one instance
reshaped_data=i_p_data.reshape(1,-1)   # 1=one row   -1=total number of columns

prediction=model.predict(reshaped_data)
print(prediction)

if (prediction[0]=='R'):
    print("the object is rock")
else:   
    print("the object is Mine")
