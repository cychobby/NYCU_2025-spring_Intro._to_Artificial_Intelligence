import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm
from typing import List, Tuple

"""
Notice:
    1) You can't add any additional package
    2) You can add or remove any function "except" fit, _build_tree, predict
    3) You can ignore the suggested data type if you want
"""

class ConvNet(nn.Module): # Don't change this part!
    def __init__(self):
        super(ConvNet, self).__init__()
        self.model = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=300)

    def forward(self, x):
        x = self.model(x)
        return x
    
class DecisionTree:
    def __init__(self, max_depth=1):
        self.max_depth = max_depth

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y = np.array(y)
        self.data_size = X.shape[0]
        total_steps = 2 ** self.max_depth
        self.progress = tqdm(total=total_steps, desc="Growing tree", position=0, leave=True)
        self.tree = self._build_tree(X, y, 0)
        self.progress.close()

    def _build_tree(self, X: pd.DataFrame, y: np.ndarray, depth: int):
        # (TODO) Grow the decision tree and return it
        self.progress.update(1)

        if len(set(y)) == 1 or depth >= self.max_depth:
            return {'label': int(np.bincount(y).argmax())}

        feature_index, threshold = self._best_split(X, y)
        if feature_index is None:
            return {'label': int(np.bincount(y).argmax())}
        X_left, y_left, X_right, y_right = self._split_data(X, y, feature_index, threshold)

        return {
            'feature_index': feature_index,
            'threshold': threshold,
            'left': self._build_tree(X_left, y_left, depth + 1),
            'right': self._build_tree(X_right, y_right, depth + 1)
        }

    def predict(self, X: pd.DataFrame)->np.ndarray:
        # (TODO) Call _predict_tree to traverse the decision tree to return the classes of the testing dataset
        return np.array([self._predict_tree(row, self.tree) for row in X.values])

    def _predict_tree(self, x, tree_node):
        # (TODO) Recursive function to traverse the decision tree
        if 'label' in tree_node:
            return tree_node['label']
    
        if x[tree_node['feature_index']] <= tree_node['threshold']:
            return self._predict_tree(x, tree_node['left'])
        else:
            return self._predict_tree(x, tree_node['right'])
        
    def _split_data(self, X: pd.DataFrame, y: np.ndarray, feature_index: int, threshold: float):
        # (TODO) split one node into left and right node 
        feature_values = X.iloc[:, feature_index]
        left_mask = feature_values <= threshold
        right_mask = feature_values > threshold

        left_dataset_X = X[left_mask]
        left_dataset_y = y[left_mask]
        right_dataset_X = X[right_mask]
        right_dataset_y = y[right_mask]
        return left_dataset_X, left_dataset_y, right_dataset_X, right_dataset_y

    def _best_split(self, X: pd.DataFrame, y: np.ndarray):
        # (TODO) Use Information Gain to find the best split for a dataset
        best_gain = -1
        best_feature_index = None
        best_threshold = None
        base_entropy = self._entropy(y)

        for i in range(X.shape[1]):
            col_values = X.iloc[:, i].values
            min_val, max_val = np.min(col_values), np.max(col_values)
            thresholds = np.linspace(min_val, max_val, num=10)  # control num of thresholds (Reduce num of trials)
            
            for t in thresholds:
                X_left, y_left, X_right, y_right = self._split_data(X, y, i, t)
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                left_entropy = self._entropy(y_left)
                right_entropy = self._entropy(y_right)

                p = len(y_left) / len(y)
                gain = base_entropy - (p * left_entropy + (1 - p) * right_entropy)
                if gain > best_gain:
                    best_gain = gain
                    best_feature_index = i
                    best_threshold = t
        return best_feature_index, best_threshold

    def _entropy(self, y: np.ndarray)->float:
        # (TODO) Return the entropy
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs + 1e-10))  # to avoid log(0), add small value

def get_features_and_labels(model: ConvNet, dataloader: DataLoader, device)->Tuple[List, List]:
    # (TODO) Use the model to extract features from the dataloader, return the features and labels
    model.to(device)
    model.eval()
    features = []
    labels = []

    with torch.no_grad():
        for images, lbls in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            outputs = model(images)
            features.extend(outputs.cpu().numpy())
            labels.extend(lbls)
    return features, labels

def get_features_and_paths(model: ConvNet, dataloader: DataLoader, device)->Tuple[List, List]:
    # (TODO) Use the model to extract features from the dataloader, return the features and path of the images
    model.to(device)
    model.eval()
    features = []
    paths = []

    with torch.no_grad():
        for images, path_list in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            outputs = model(images)
            features.extend(outputs.cpu().numpy())
            paths.extend(path_list)
    return features, paths