import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "src/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_accuracy(model_names, accuracies):
    plt.figure(figsize=(8,5))
    sns.barplot(x=model_names, y=accuracies, palette="viridis")
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0,1)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.savefig(f"{OUTPUT_DIR}/accuracy.png", dpi=300)
    plt.close()


def plot_metric(model_name, metric_values, metric_name):
    plt.figure(figsize=(8,5))
    plt.bar(range(len(metric_values)), metric_values, color="skyblue")
    plt.title(f"{model_name} — {metric_name}")
    plt.xlabel("Class Index")
    plt.ylabel(metric_name)
    plt.ylim(0,1)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_{metric_name}.png", dpi=300)
    plt.close()


def plot_confusion_matrix(model_name, cm, classes):
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"{model_name} — Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_confusion_matrix.png", dpi=300)
    plt.close()
