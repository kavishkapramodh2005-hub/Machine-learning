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
    x["Sex"] = x["Sex"].map({"male": 0, "female": 1})
    x = pd.get_dummies(x, columns=["Embarked"], dtype=int)
    x_train, x_validation, y_train, y_validation = train_test_split(x, y, train_size=0.8, seed=42)
    age_median = x_train["Age"].median()
    x_train = x_train.fillna({"Age": age_median})
    x_validation = x_validation.fillna({"Age": age_median})
    print(f"Training set is {len(x_train)}.")
    print(f"Validation set is {len(x_validation)}.")
    return x_train, x_validation, y_train, y_validation
def entropy(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))
def split_data(x, feature, threshold):
    left_mask = x[:, feature] <= threshold
    return left_mask, ~left_mask
def information_gain(y, left_mask, right_mask):
    left_weight = left_mask.sum() / len(y)
    right_weight = right_mask.sum() / len(y)
    child_entropy = left_weight * entropy(y[left_mask]) + right_weight * entropy(y[right_mask])
    return entropy(y) - child_entropy
def best_split(x, y):
    best_feature = None
    best_threshold = None
    best_gain = 0.0
    for feature in range(x.shape[1]):
        values = np.unique(x[:, feature])
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            left_mask, right_mask = split_data(x, feature, threshold)
            gain = information_gain(y, left_mask, right_mask)
            if gain > best_gain:
                best_feature = feature
                best_threshold = threshold
                best_gain = gain
    return best_feature, best_threshold
def accuracy(y_true, y_pred):
    return np.mean(np.asarray(y_true) == y_pred)
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
class DecisionTree:
    def __init__(self, x, y, depth=5, min_split=5):
        self.data = x.to_numpy(dtype=float)
        self.target = y.to_numpy(dtype=int)
        self.depth = depth
        self.min_split = min_split
        self.root = None
    def fit(self):
        self.root = self._build(self.data, self.target, 0)
    def _build(self, x, y, current_depth):
        majority = np.bincount(y).argmax()
        if current_depth >= self.depth or len(y) < self.min_split or len(np.unique(y)) == 1:
            return Node(value=majority)
        feature, threshold = best_split(x, y)
        if feature is None:
            return Node(value=majority)
        left_mask, right_mask = split_data(x, feature, threshold)
        left = self._build(x[left_mask], y[left_mask], current_depth + 1)
        right = self._build(x[right_mask], y[right_mask], current_depth + 1)
        return Node(feature, threshold, left, right)
    def _predict_row(self, row, node):
        if node.value is not None:
            return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)
    def predict(self, x):
        rows = x.to_numpy(dtype=float)
        return np.array([self._predict_row(row, self.root) for row in rows])

