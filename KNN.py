import numpy as np
import operator

'''
function to calculate cartesian distance
'''
def cartesianDistance(trainFeatures, testFeatures):
    similarityScore = 0.0
    for m in range(len(trainFeatures)):
        similarityScore += (trainFeatures[m] - testFeatures[m]) ** 2
    similarityScore = similarityScore ** 0.5    
    return similarityScore
'''
function to minkowski Distance
'''
def minkowskiDistance(trainFeatures, testFeatures, p=2):
    return np.sum(np.abs(trainFeatures - testFeatures)**p)**(1/p)

'''
function to manhattan Distance
'''
def manhattanDistance(trainFeatures, testFeatures):
    return np.abs(trainFeatures - testFeatures).sum()

def runDistance(trainFeatures, testFeatures, distance_type):
    distance = 0
    if distance_type == 0:
        distance = cartesianDistance(trainFeatures, testFeatures)
    if distance_type == 1:
        distance = minkowskiDistance(trainFeatures, testFeatures)
    if distance_type == 2:
        distance = manhattanDistance(trainFeatures, testFeatures)
    return distance    

'''
this method will loop each train features records and compare its similarity with test features and append its siialrity to array.
array will be sort to get first top K similar records
'''
def fit_predict(trainLabels, trainFeatures, testFeatures, K, function):
    similarityScore = []
    K_neighbors = []
    for i in range(len(trainFeatures)):
        similarityScore.append([trainLabels[i], runDistance(trainFeatures[i], testFeatures, function)]) #get similarity between train and test features 
    similarityScore.sort(key = operator.itemgetter(1))#sort the score
    for m in range(K):
        K_neighbors.append(similarityScore[m][0]) #select top neighbours
    return K_neighbors


