import numpy as np
import pandas as pd
def train_test_split(x, y, train_size, seed):
    rng = np.random.default_rng(seed)
    indexes = rng.permutation(len(x))
    split = int(len(x) * train_size)
    train_idx = indexes[:split]
    val_idx = indexes[split:]
    return x.iloc[train_idx], x.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx]
def import_data():
    data = pd.read_csv(r"E:\Semester 2\Programming\ML & NN\Supervise\decision tree\data\titanic_train.csv")
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    x = data[features].copy()
    y = data["Survived"]
    #make sex feature to binary
    x["Sex"] = x["Sex"].map({"male": 0, "female": 1})
    x = pd.get_dummies(x, columns=["Embarked"])
    x_train, x_validation, y_train, y_validation = train_test_split(x, y, train_size=0.8,seed = 42)
    #if data is missing,we assume the median
    age_median = x_train["Age"].median()
    x_train = x_train.fillna({"Age": age_median})
    x_validation = x_validation.fillna({"Age": age_median})
    print(f"Training set is {len(x_train)}.")
    print(f"Validation set is {len(x_validation)}.")
    return x_train,x_validation,y_train,y_validation
#main model
class decision_tree():
    def __init__(self,x,y,depth = 5,min_split = 5):
        self.data = x
        self.target = y
        self.depth = 5
        self,min_split = min_split
    def fit(self):
        all_indexs = len(self.data)
        for i in range(self.depth):
            