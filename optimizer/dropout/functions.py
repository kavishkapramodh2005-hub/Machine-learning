import numpy as np
from torchvision import datasets
from math import floor
from PIL import Image, ImageOps,ImageFilter
import matplotlib.pyplot as plt

def two_class_data(dataset, class_a, class_b):
    X = np.array(dataset.data)               
    y = np.array(dataset.targets)             
    mask = (y == class_a) | (y == class_b)   
    X = X[mask]                             
    y = (y[mask] == class_a).astype(np.float32)   
    return X, y

def get_the_data(dataset_class=datasets.MNIST):
    data_dir = r"E:\Semester 2\Programming\ML & NN\optimizer\dropout\dataMNIST"
    train_set = dataset_class(root=data_dir, train=True, download=True)    
    test_set = dataset_class(root=data_dir, train=False, download=True)   

    X_train = np.array(train_set.data)      
    y_train = np.array(train_set.targets)    
    X_test = np.array(test_set.data)         
    y_test = np.array(test_set.targets)     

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

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)    
    e = np.exp(z)                              
    return e / np.sum(e, axis=1, keepdims=True) 

def make_onehot(y_train, y_vali, y_test, num_classes=10):
    y_train = np.eye(num_classes)[y_train.astype(int)] 
    y_vali = np.eye(num_classes)[y_vali.astype(int)]
    y_test = np.eye(num_classes)[y_test.astype(int)]
    return y_train, y_vali, y_test    

#let initialize the parameters with xavier init.For this we can even us He init(sqrd(2/N_in))                 
class make_model():
    def __init__(self, seed=0):
        np.random.seed(seed)                      
        self.parameters = {}                      
       
        self.parameters["W1"] = np.random.randn(784, 256) * np.sqrt(2 / (784 + 256))   
        self.parameters["b1"] = np.zeros((1, 256))                              

        self.parameters["W2"] = np.random.randn(256, 128) * np.sqrt(2 / (128 + 256))
        self.parameters["b2"] = np.zeros((1, 128))

        
        self.parameters["W3"] = np.random.randn(128, 10) * np.sqrt(2 / (128 + 10))
        self.parameters["b3"] = np.zeros((1, 10))

def forward_prop_with_dropout(parameters,data,keep_prob):
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]
    W3 = parameters["W3"]
    b3 = parameters["b3"]
    
    Z1 = np.dot(data,W1) + b1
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
    
    return A3, cache
    
def compute_cost(y_hat,y_target):
    m = y_target.shape[0]                              
    return -np.sum(y_target * np.log(y_hat + 1e-12)) / m

# GRADED FUNCTION: backward_propagation_with_dropout

def backward_propagation_with_dropout(X, Y, cache, keep_prob):
    m = X.shape[0]
    (Z1, D1, A1, W1, b1, Z2, D2, A2, W2, b2, Z3, A3, W3, b3) = cache

    dZ3 = A3 - Y
    dW3 = np.dot(A2.T, dZ3) / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    dA2 = np.dot(dZ3, W3.T)
    dA2 = dA2 * D2
    dA2 = dA2 / keep_prob
    dZ2 = dA2 * (Z2 > 0)
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = np.dot(dZ2, W2.T)
    dA1 = dA1 * D1
    dA1 = dA1 / keep_prob
    dZ1 = dA1 * (Z1 > 0)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    gradients = {"dZ3": dZ3, "dW3": dW3, "db3": db3, "dA2": dA2,
                 "dZ2": dZ2, "dW2": dW2, "db2": db2, "dA1": dA1,
                 "dZ1": dZ1, "dW1": dW1, "db1": db1}

    return gradients

def forward_prop(parameters, data):
    W1, b1 = parameters["W1"], parameters["b1"]
    W2, b2 = parameters["W2"], parameters["b2"]
    W3, b3 = parameters["W3"], parameters["b3"]

    Z1 = np.dot(data, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = relu(Z2)

    Z3 = np.dot(A2, W3) + b3
    A3 = softmax(Z3)

    cache = (Z1, A1, W1, b1, Z2, A2, W2, b2, Z3, A3, W3, b3)
    return A3, cache


def backward_propagation(X, Y, cache):
    m = X.shape[0]
    (Z1, A1, W1, b1, Z2, A2, W2, b2, Z3, A3, W3, b3) = cache

    dZ3 = A3 - Y
    dW3 = np.dot(A2.T, dZ3) / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    dA2 = np.dot(dZ3, W3.T)
    dZ2 = dA2 * (Z2 > 0)
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * (Z1 > 0)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2, "dW3": dW3, "db3": db3}


def initialize_adam(parameters):
    v = {}
    s = {}
    for key in parameters:
        v["d" + key] = np.zeros_like(parameters[key])
        s["d" + key] = np.zeros_like(parameters[key])
    return v, s


def update_parameters_with_adam(parameters, grads, v, s, t, learning_rate=0.001,beta1=0.9, beta2=0.999, epsilon=1e-8):
    L = len(parameters) // 2
    for k in range(1, L + 1):
        for name in ("W", "b"):
            key = name + str(k)
            g = grads["d" + key]

            v["d" + key] = beta1 * v["d" + key] + (1 - beta1) * g
            s["d" + key] = beta2 * s["d" + key] + (1 - beta2) * g ** 2

            v_hat = v["d" + key] / (1 - beta1 ** t)
            s_hat = s["d" + key] / (1 - beta2 ** t)

            parameters[key] = parameters[key] - learning_rate * v_hat / (np.sqrt(s_hat) + epsilon)
    return parameters, v, s

def accuracy(parameters, x, y_onehot):
    A3, _ = forward_prop(parameters, x)
    predictions = np.argmax(A3, axis=1)
    labels = np.argmax(y_onehot, axis=1)
    return np.mean(predictions == labels)



def prepare_digit(path, mean, std, invert=True):
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32)
    background = np.median(arr)
    ink = background - arr if invert else arr - background
    ink = np.clip(ink, 0, None)
    if ink.max() < 10:
        raise ValueError("No digit found in the image")
    ink = ink / ink.max() * 255
    ink[ink < 0.3 * 255] = 0
    img = Image.fromarray(ink.astype(np.uint8))
    img = img.crop(img.getbbox())
    w, h = img.size
    img = img.filter(ImageFilter.MaxFilter(max(3, 2 * round(0.025 * max(w, h)) + 1)))
    scale = 20 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - img.size[0]) // 2, (28 - img.size[1]) // 2))
    arr = np.array(canvas, dtype=np.float32)
    return ((arr - mean) / std).reshape(1, -1), canvas


def predict_digit(path, params, mean, std, invert=True):
    x, canvas = prepare_digit(path, mean, std, invert)
    A3, _ = forward_prop(params, x)
    probs = A3[0]
    digit = int(np.argmax(probs))
    plt.imshow(canvas, cmap="gray")
    plt.title(f"Prediction: {digit} ({probs[digit] * 100:.1f}%)")
    plt.axis("off")
    plt.show()
    return digit, probs