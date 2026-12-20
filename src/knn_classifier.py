import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def read_csv(file_path: str) -> pd.DataFrame:
    """
    Reads a CSV file and returns its content as a pandas DataFrame.

    Parameters:
    file_path (str): Path to the CSV file.

    Returns:
    pd.DataFrame: Loaded data.
    """
    data = pd.read_csv(file_path)
    return data


def train_knn_classifier(X: np.array, y: np.array, k: int) -> KNeighborsClassifier:
    """
    Trains a K-Nearest Neighbors classifier.

    Parameters:
    X (np.array): Feature matrix.
    y (np.array): Target vector.
    k (int): Number of neighbors.

    Returns:
    KNeighborsClassifier: Trained K-NN model.
    """
    # k must be a whole number from 1 to the number of training samples.
    # A wrong k is reported, never changed silently: a different k is a different model.
    n_samples = len(X)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if k > n_samples:
        raise ValueError(
            f"k={k} is larger than the number of training samples ({n_samples}). "
            f"Choose k between 1 and {n_samples}."
        )
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X, y)

    return model


def evaluate_model(y_true: np.array, y_pred: np.array) -> dict:
    """
    Evaluates the model using various metrics.

    Parameters:
    y_true (np.array): True target values.
    y_pred (np.array): Predicted target values.

    Returns:
    dict: Evaluation metrics (accuracy, precision, recall, F1-score).
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-Score": f1}


def visualize_decision_boundary(X: np.array, y: np.array, model: KNeighborsClassifier) -> None:
    """
    Visualizes the decision boundary of the K-NN classifier.

    Parameters:
    X (np.array): Feature matrix.
    y (np.array): Target vector.
    model (KNeighborsClassifier): Trained K-NN model.
    """
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    # A fixed number of grid points per axis (not a fixed step), so memory use stays
    # the same whatever the scale of the features: 300 x 300 = 90,000 points at most.
    # (A step of 0.1 over a 0-1000 range would mean about 100 million points.)
    grid_points = 300
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_points), np.linspace(y_min, y_max, grid_points))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.Paired)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", cmap=plt.cm.Paired)
    plt.xlabel("Feature1")
    plt.ylabel("Feature2")
    plt.title("K-NN Decision Boundary")
    plt.show()


if __name__ == "__main__":
    # Step 1: Generate synthetic dataset
    file_path = "../data.csv"

    # Step 2: Read the dataset
    data = read_csv(file_path)

    # Step 3: Prepare the data
    X = data[["Feature1", "Feature2"]].values
    y = data["Target"].values

    # Step 4: Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 5: Train the K-NN model
    k = 5
    model = train_knn_classifier(X_train, y_train, k)

    # Step 6: Evaluate the model
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print("Model Evaluation Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")

    # Step 7: Visualize the decision boundary
    visualize_decision_boundary(X_test, y_test, model)
