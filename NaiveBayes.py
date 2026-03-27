import numpy as np
import math

global nb_mean, nb_var, nb_posterior, labels

#function to train Naive Bayes by using training features and labels
def fit(X_train, y_train):
    global nb_mean, nb_var, nb_posterior, labels
    instances, features = X_train.shape #get size of dataset
    labels = np.unique(y_train) #get number of unique labels to calculate probability for each instancxes
    label_count = len(labels)

    nb_mean = np.zeros((label_count, features), dtype=np.float64) #variables to calculate mean, variance and probability
    nb_var = np.zeros((label_count, features), dtype=np.float64)
    nb_posterior =  np.zeros(label_count, dtype=np.float64)
    # get var, mean and posterior
    for index, label in enumerate(labels):
        label_instances = X_train[y_train == label]
        nb_mean[index, :] = label_instances.mean(axis=0)
        nb_var[index, :] = label_instances.var(axis=0)
        nb_posterior[index] = label_instances.shape[0] / float(instances)
        

#function to calculate probability
def calculateProbability(class_label, X_test):
    means = nb_mean[class_label]
    variance = nb_var[class_label]
    total = np.exp(- (X_test - means) **2 / (2 * variance))
    denoms = np.sqrt(2 * np.pi * variance)
    return total / denoms

#function to perform prediction on given test data
def predict(X_test):
    predictedLabels = [classifyTestData(instance) for instance in X_test] #call classifyTestData function to get predicted label
    return np.asarray(predictedLabels)

#function to calculate probability for each test instances
def classifyTestData(X_test):
    probs = []
    # calculate probs for each label
    for index, label in enumerate(labels):
        prob_value = np.log(nb_posterior[index])
        prob = np.sum(np.log(calculateProbability(index, X_test)))
        prob = prob_value + prob
        probs.append(prob)
    return labels[np.argmax(probs)]




