import pandas as pd
import numpy as np
from pathlib import Path
import pickle

from data_prep import load_raw, clean_dataset
from utils import train_test_split
from metrics import accuracy, precision_recall_f1

from models.naive_bayes import GaussianNaiveBayes
from models.knn import KNN
from models.softmax import SoftmaxRegression
from models.random_forest import RandomForest

from plot_reports import (
    plot_accuracy,
    plot_metric,
    plot_confusion_matrix
)

OUTPUT_DIR = "src/outputs"
Path(OUTPUT_DIR).mkdir(exist_ok=True)


def run_all():
    # ------------------------------------------
    # 1. PREPARE DATA
    # ------------------------------------------
    print("Preparing data...")
    raw = load_raw()
    cleaned = clean_dataset(raw)

    # Separate X, y
    target_col = "Obesity Level"
    X = cleaned.drop(columns=[target_col]).to_numpy(dtype=float)
    y = cleaned[target_col].to_numpy()

    # TRAIN-TEST SPLIT
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # For accuracy comparison plot
    model_names = []
    accuracies = []

    # =======================================================
    # Helper wrapper
    # =======================================================
    def evaluate_and_plot(model_name, y_test, y_pred):
        from metrics import accuracy, precision_recall_f1

        acc = accuracy(y_test, y_pred)
        prec, rec, f1, cm, classes = precision_recall_f1(y_test, y_pred)

        model_names.append(model_name)
        accuracies.append(acc)

        # Save confusion matrix
        plot_confusion_matrix(model_name, cm, classes)

        # Save precision, recall, f1-score
        plot_metric(model_name, prec, "precision")
        plot_metric(model_name, rec, "recall")
        plot_metric(model_name, f1, "f1-score")

        print(f"{model_name} Accuracy: {acc:.4f}")
        return acc

    # =======================================================
    # 2. NAIVE BAYES
    # =======================================================
    print("\nTraining Gaussian Naive Bayes...")
    nb = GaussianNaiveBayes()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    pickle.dump(nb, open("src/models/naive_bayes.pkl", "wb"))
    evaluate_and_plot("naive_bayes", y_test, nb_pred)

    # =======================================================
    # 3. KNN
    # =======================================================
    print("\nTraining KNN...")
    knn = KNN(k=5)
    knn.fit(X_train, y_train)
    knn_pred = knn.predict(X_test)
    pickle.dump(knn, open("src/models/knn.pkl", "wb"))
    evaluate_and_plot("knn", y_test, knn_pred)

    # =======================================================
    # 4. SOFTMAX REGRESSION
    # =======================================================
    print("\nTraining Softmax Regression...")
    soft = SoftmaxRegression(lr=0.05, epochs=1500)
    soft.fit(X_train, y_train)
    soft_pred = soft.predict(X_test)
    pickle.dump(soft, open("src/models/softmax.pkl", "wb"))
    evaluate_and_plot("softmax", y_test, soft_pred)

    # =======================================================
    # 5. RANDOM FOREST
    # =======================================================
    print("\nTraining Random Forest...")
    rf = RandomForest(n_estimators=10, max_depth=8)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    pickle.dump(rf, open("src/models/random_forest.pkl", "wb"))
    evaluate_and_plot("random_forest", y_test, rf_pred)

    # =======================================================
    # 6. SAVE ACCURACY COMPARISON PLOT
    # =======================================================
    plot_accuracy(model_names, accuracies)

    print("\n📊 All plots saved in the outputs/ folder!")
    print("Done.\n")


if __name__ == '__main__':
    run_all()
