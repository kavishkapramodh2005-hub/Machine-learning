import numpy as np
import pandas as pd
def import_data():
    data = pd.read_csv(r"E:\Semester 2\Programming\ML & NN\Supervise\decision tree\data\titanic_train.csv")
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    x = data[features].copy()
    y = data["Survived"]
    #make sex feature to binary
    x["Sex"] = x["Sex"].map({"male": 0, "female": 1})
    x = pd.get_dummies(x, columns=["Embarked"])

    x_train, x_validation, y_train, y_validation = train_test_split(x, y, train_size=0.8)
    #if data is missing,we assume the median
    age_median = x_train["Age"].median()
    x_train = x_train.fillna({"Age": age_median})
    x_validation = x_validation.fillna({"Age": age_median})

    print(f"Training set is {len(x_train)}.")
    print(f"Validation set is {len(x_validation)}.")