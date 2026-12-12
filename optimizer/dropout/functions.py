import numpy as np
from torchvision import datasets
from math import floor
def two_class_data(dataset, class_a, class_b):
    X = np.array(dataset.data)               
    y = np.array(dataset.targets)             
    mask = (y == class_a) | (y == class_b)   
    X = X[mask]                             
    y = (y[mask] == class_a).astype(np.float32)   
    return X, y

def get_the_data(dataset_class=datasets.CIFAR10, class_a=3, class_b=5):   
    data_dir = r"E:\Semester 2\Programming\ML & NN\optimizer\dropout\dataMNIST"
    train_set = dataset_class(root=data_dir, train=True, download=True)    
    test_set = dataset_class(root=data_dir, train=False, download=True)
    X_train, y_train = two_class_data(train_set, class_a, class_b)
    X_test, y_test = two_class_data(test_set, class_a, class_b)
    return X_train, y_train, X_test, y_test

def normalizaling(x_train, x_vali,x_test):
    x_train = x_train.astype(np.float32)          
    x_test = x_test.astype(np.float32)
    x_vali = x_vali.astype(np.float32)
    mean, std = x_train.mean(), x_train.std()     
    return (x_train - mean) / std, (x_vali - mean) / std  , (x_test - mean) / std

def data_split(data_set,target,size):
    lenght = len(data_set)
    
    if lenght != len(target):
        print("Dimention mismatch")
        return
    data_set_1 = data_set[0:floor(lenght*size)]
    target_1 = target[0:floor(lenght*size)]
    data_set_2 = data_set[floor(lenght*size): lenght]
    target_2 = target[floor(lenght*size): lenght]
    return data_set_1,target_1,data_set_2,target_2
#In this cell we are going to make the model with 50 and 25 neurons in hidden layer

def relu(z):
    return np.maximum(z,0)

def soft_max(z):
    denominator = np.sum(np.exp(z))
    return np.exp(z) / denominator
class make_model():
    def __init__(self, seed=0):
        np.random.seed(seed)                      
        self.parameters = {}                      
       
        self.parameters["W1"] = np.random.randn(784, 50) * np.sqrt(2 / 784 + 50)   
        self.parameters["b1"] = np.zeros((1, 50))                              

        self.parameters["W2"] = np.random.randn(50, 25) * np.sqrt(2 / 50 + 25)
        self.parameters["b2"] = np.zeros((1, 25))

        
        self.parameters["W3"] = np.random.randn(25, 10) * np.sqrt(2 / 25 + 10)
        self.parameters["b3"] = np.zeros((1, 10))

def forward_prop_with_dropout(parameters,data,keep_prob = 0.8):
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]
    W3 = parameters["W3"]
    b3 = parameters["b3"]
    
    Z1 = np.dot(W1,data) + b1
    A1 = relu(Z1)
    
    D1 = np.random.rand(A1.shape[0], A1.shape[1])
    D1 = (D1 < keep_prob).astype(int)
    A1 = A1 * D1
    A1 = A1 / keep_prob
    
    Z2 = np.dot(A1,W2) + b2
    A2 = relu(Z2)
    
    D2 = np.random.rand(A2.shape[0], A2.shape[1])
    D2 = (D2 < keep_prob).astype(int)
    A2 = A2 * D2
    A2 = A2 / keep_prob
    
    Z3 = np.dot(A2,W3) + b3
    A3 = softmax(Z3)
    
    cache = (Z1, D1, A1, W1, b1, Z2, D2, A2, W2, b2, Z3, A3, W3, b3)
    
    