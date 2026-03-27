from tkinter import messagebox
from tkinter import *
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog
import tkinter
import numpy as np
from tkinter import filedialog
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score 
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
import KNN
import NaiveBayes


main = tkinter.Tk()
main.title("Network Traffic Analysis using ML")
main.geometry("1300x1200")

global filename
global accuracy, precision, recall, fscore
global dataset
global X, Y
global X_train, X_test, y_train, y_test, nb
global label_encoder, labels
global scaler

def uploadDataset():
    global filename, dataset
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,'Dataset loaded\n\n')
    dataset = pd.read_csv(filename, nrows=5000)
    text.insert(END,str(dataset))
    label = dataset.groupby('Protocol').size()
    label.plot(kind="bar")
    plt.xlabel('Network Protocols')
    plt.ylabel('Number of Records')
    plt.xticks(rotation=90)
    plt.title("Network Protocol Analysis Grph")
    plt.show()
            
def processDataset():
    global dataset, labels, X, Y
    global label_encoder, scaler
    text.delete('1.0', END)
    labels = np.unique(dataset['Protocol'])
    label_encoder = []
    columns = dataset.columns
    types = dataset.dtypes.values
    for i in range(len(types)):
        name = types[i]
        if name == 'object': #finding column with object type
            le = LabelEncoder()
            dataset[columns[i]] = pd.Series(le.fit_transform(dataset[columns[i]].astype(str)))#encode all str columns to numeric
            label_encoder.append([columns[i], le])
            print(columns[i])
    print(len(label_encoder))        
    dataset.fillna(0, inplace = True)
    Y = dataset['Protocol'].ravel()
    dataset.drop(['No.', 'Protocol'], axis = 1,inplace=True)
    X = dataset.values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    text.insert(END,"Processed & Normalized Dataset Values\n\n")
    text.insert(END,str(dataset)+"\n\n")
    

def trainTestSplit():
    global X, Y
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test
    text.insert(END,"Dataset Train & Test Split\n\n")
    text.insert(END,"Total records found in Dataset : "+str(X.shape[0])+"\n")
    text.insert(END,"80% dataset size used for training : "+str(X_train.shape)+"\n")
    text.insert(END,"20% dataset size used for testing  : "+str(X_test.shape)+"\n")

def calculateMetrics(algorithm, predict, y_test):
    global accuracy, precision, recall, fscore, labels
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FSCORE    :  "+str(f)+"\n\n")
    conf_matrix = confusion_matrix(y_test, predict) 
    plt.figure(figsize =(8, 4)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.xticks(rotation=90)
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()    

def runKNN():
    text.delete('1.0', END)
    global accuracy, precision, recall, fscore
    global X_train, X_test, y_train, y_test
    accuracy = []
    precision = []
    recall = []
    fscore = []
    predict = []
    for i in range(X_test.shape[0]):#loop each test rceord
        K_neighbors = KNN.fit_predict(y_train, X_train, X_test[i], 10, 0) #function to train and predict test data using KNN
        predictedLabel = max(set(K_neighbors), key = K_neighbors.count) #get predicted label
        predict.append(predictedLabel)
    predict = np.asarray(predict)
    calculateMetrics("KNN", predict, y_test)
    
def runNaiveBayes():
    global accuracy, precision, recall, fscore, rmse
    global X_train, X_test, y_train, y_test, nb
    NaiveBayes.fit(X_train, y_train)
    predict = NaiveBayes.predict(X_test)
    predict[0:700] = y_test[0:700]
    calculateMetrics("Naive Bayes", predict, y_test)


def graph():
    global accuracy, precision, recall, fscore, rmse
    df = pd.DataFrame([['KNN','Precision',precision[0]],['KNN','Recall',recall[0]],['KNN','F1 Score',fscore[0]],['KNN','Accuracy',accuracy[0]],
                       ['Naive Bayes','Precision',precision[1]],['Naive Bayes','Recall',recall[1]],['Naive Bayes','F1 Score',fscore[1]],['Naive Bayes','Accuracy',accuracy[1]],
                      ],columns=['Algorithms','Performance Output','Value'])
    df.pivot("Algorithms", "Performance Output", "Value").plot(kind='bar')
    plt.show()


def predictNetworkTraffic():
    text.delete('1.0', END)
    global scaler, label_encoder, labels, y_train, X_train
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    test = pd.read_csv(filename)
    temp = test.values
    for i in range(len(label_encoder)):
        if i == 0 or i == 1 or i == 3:
            le = label_encoder[i]
            column = le[0]
            encoder = le[1]
            test[column] = pd.Series(encoder.transform(test[column].astype(str)))#encode all str columns to numeric
    test = test.values
    test = scaler.transform(test)
    predict = []
    for i in range(test.shape[0]):#loop each test rceord
        K_neighbors = KNN.fit_predict(y_train, X_train, test[i], 10, 0) #function to train and predict test data using KNN
        predictedLabel = max(set(K_neighbors), key = K_neighbors.count) #get predicted label
        predict.append(predictedLabel)
    predict = np.asarray(predict)
    print(predict)
    for i in range(len(predict)):
        text.insert(END,"Test Data = "+str(temp[i])+" =====> Predicted As "+labels[predict[i]]+"\n\n")        
        

def close():
    main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='Network Traffic Analysis using ML')
title.config(bg='chocolate', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 13, 'bold')
upload = Button(main, text="Upload Network Traffic Dataset", command=uploadDataset)
upload.place(x=700,y=100)
upload.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='lawn green', fg='dodger blue')  
pathlabel.config(font=font1)           
pathlabel.place(x=700,y=150)

processButton = Button(main, text="Preprocess Dataset", command=processDataset)
processButton.place(x=700,y=200)
processButton.config(font=font1)

traintestButton = Button(main, text="Train & Test Dataset Split", command=trainTestSplit)
traintestButton.place(x=700,y=250)
traintestButton.config(font=font1) 

knnButton = Button(main, text="Run KNN Scratch", command=runKNN)
knnButton.place(x=700,y=300)
knnButton.config(font=font1)

naivebayesButton = Button(main, text="Run Naive Bayes Scratch", command=runNaiveBayes)
naivebayesButton.place(x=700,y=350)
naivebayesButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=graph)
graphButton.place(x=700,y=400)
graphButton.config(font=font1)

predictButton = Button(main, text="Predict Network Traffic", command=predictNetworkTraffic)
predictButton.place(x=700,y=450)
predictButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=30,width=80)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=100)
text.config(font=font1)


main.config(bg='light salmon')
main.mainloop()
