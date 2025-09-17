# src/utils.py
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_fscore_support
import numpy as np
import os
import json


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar', checkpoint_dir='checkpoints'):
    """保存模型检查点"""
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    if is_best:
        best_filepath = os.path.join(checkpoint_dir, 'model_best.pth.tar')
        torch.save(state, best_filepath)
        print(f" => Saved new best model to {best_filepath}")


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        print(f" => No checkpoint found at '{checkpoint_path}'")
        return None
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))  # 先加载到CPU
    model.load_state_dict(checkpoint['state_dict'])
    start_epoch = checkpoint['epoch']
    best_acc = checkpoint.get('best_acc', 0)  # 使用 .get 避免旧版本checkpoint报错
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer'])
    print(f" => Loaded checkpoint '{checkpoint_path}' (epoch {start_epoch}, best_acc: {best_acc:.2f}%)")
    return model, optimizer, start_epoch, best_acc


def plot_loss_curves(train_losses, val_losses, save_path='results/loss_curve.png'):
    """绘制并保存 Loss 曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    plt.savefig(save_path)
    plt.close()
    print(f" => Loss curve saved to {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path='results/confusion_matrix.png'):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    plt.savefig(save_path)
    plt.close()
    print(f" => Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_scores, save_path='results/roc_curve.png'):
    """绘制并保存 ROC 曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    plt.savefig(save_path)
    plt.close()
    print(f" => ROC curve saved to {save_path}")


def calculate_metrics(y_true, y_pred, y_scores):
    """计算并返回各项指标"""
    accuracy = (y_pred == y_true).mean()
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred,
                                                               average='binary')  # 'binary' for 2 classes

    # Handle cases where y_scores might not be available or applicable for ROC
    try:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
    except Exception:
        roc_auc = float('nan')  # Or handle appropriately

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
    return metrics


def save_metrics(metrics, save_path='results/metrics.json'):
    """保存指标到 JSON 文件"""
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f" => Metrics saved to {save_path}")