import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
import argparse
import os
from tqdm import tqdm
import numpy as np
import json
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, roc_curve, auc  # <--- 新增导入
import matplotlib.pyplot as plt  # <--- 新增导入
import seaborn as sns  # <--- 新增导入

from dataset import get_dataloaders
from model_efficientnetv2 import create_efficientnetv2_s
from model_vit import create_vit_b16
from model_swin import create_swin_t
from model_mlpmixer import create_mixer_b16
from utils import plot_loss_curves


# --- 新增绘图函数 ---

def plot_confusion_matrix(y_true, y_pred, save_path, class_names=['Class 0', 'Class 1']):
    """
    绘制并保存混淆矩阵图。
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_probs, roc_auc, save_path):
    """
    绘制并保存ROC曲线图。
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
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
    plt.savefig(save_path)
    plt.close()
    print(f"ROC curve saved to {save_path}")


# --- 训练和验证函数 ---

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss, total_preds, correct_preds = 0.0, 0, 0
    pbar = tqdm(train_loader, desc="Training (Com Model)", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct_preds += torch.sum(preds == labels.data)
        total_preds += inputs.size(0)
        pbar.set_postfix(loss=loss.item())
    epoch_loss = running_loss / total_preds
    epoch_acc = correct_preds.float() / total_preds
    return epoch_loss, epoch_acc.item()


def validate_one_epoch(model, val_loader, criterion, device):
    """
    修改: 此函数现在返回原始标签、预测和概率，以便后续绘图。
    """
    model.eval()
    running_loss, total_samples = 0.0, 0
    all_labels, all_predictions, all_probabilities = [], [], []
    pbar = tqdm(val_loader, desc="Validating (Com Model)", leave=False)
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)
            probabilities = F.softmax(outputs, dim=1)
            _, preds = torch.max(probabilities, 1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())
            # 假设正类是索引为1的类别
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())

    epoch_loss = running_loss / total_samples
    metrics = {
        "loss": epoch_loss,
        "accuracy": np.mean(np.array(all_predictions) == np.array(all_labels)),
        "precision": precision_score(all_labels, all_predictions, average='binary', zero_division=0),
        "recall": recall_score(all_labels, all_predictions, average='binary', zero_division=0),
        "f1_score": f1_score(all_labels, all_predictions, average='binary', zero_division=0),
        "roc_auc": roc_auc_score(all_labels, all_probabilities) if len(np.unique(all_labels)) > 1 else 0.5
    }
    # <--- 修改: 返回标签、预测和概率
    return metrics, all_labels, all_predictions, all_probabilities


def main(args):
    # --- 初始化 ---
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}.")
    print("--- WARNING: Running in 'Com Model' generation mode. Expect poor performance. ---")

    # --- 数据加载 ---
    print("Loading data...")
    train_loader, val_loader, _, _ = get_dataloaders(args.data_dir, args.batch_size, args.image_size, args.num_workers)

    # --- 模型创建 ---
    print(f"Creating model: {args.model_name} (from scratch)")
    model_map = {
        'efficientnetv2_s': create_efficientnetv2_s,
        'vit_b16': create_vit_b16,
        'swin_t': create_swin_t,
        'mixer_b16': create_mixer_b16
    }
    model = model_map[args.model_name](num_classes=args.num_classes, pretrained=False).to(device)

    criterion = nn.CrossEntropyLoss()
    print(f"Using poor optimizer (SGD) with high learning rate ({args.lr})")
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    train_losses, val_losses = [], []
    best_val_metrics = None

    # --- 训练循环 ---
    print(f"--- Starting simplified training for {args.epochs} epochs ---")
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # <--- 修改: 更新函数调用以接收新返回值
        val_metrics, _, _, _ = validate_one_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_metrics['loss'])

        if best_val_metrics is None or val_metrics['loss'] < best_val_metrics['loss']:
            best_val_metrics = val_metrics
            best_val_metrics['epoch'] = epoch + 1

        print(
            f"Epoch {epoch + 1:02}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy'] * 100:.2f}%")

    # --- 训练结束，评估和保存结果 ---
    print("\n--- Training finished. Starting final evaluation and visualization. ---")
    # <--- 新增: 在训练结束后，使用最终模型进行一次完整的验证，以获取用于绘图的数据
    final_metrics, final_labels, final_preds, final_probs = validate_one_epoch(model, val_loader, criterion, device)
    print(f"Final Validation Metrics: Accuracy={final_metrics['accuracy']:.4f}, ROC AUC={final_metrics['roc_auc']:.4f}")

    # 绘制损失曲线
    plot_name = f'loss_curve_com_{args.model_name}.png'
    plot_path = os.path.join(args.results_dir, plot_name)
    plot_loss_curves(train_losses, val_losses, save_path=plot_path)
    print(f"Loss curve saved to {plot_path}")

    # <--- 新增: 绘制并保存混淆矩阵
    cm_plot_name = f'confusion_matrix_com_{args.model_name}.png'
    cm_plot_path = os.path.join(args.results_dir, cm_plot_name)
    plot_confusion_matrix(final_labels, final_preds, cm_plot_path,
                          class_names=[f'Class {i}' for i in range(args.num_classes)])

    # <--- 新增: 绘制并保存ROC曲线
    roc_plot_name = f'roc_curve_com_{args.model_name}.png'
    roc_plot_path = os.path.join(args.results_dir, roc_plot_name)
    plot_roc_curve(final_labels, final_probs, final_metrics['roc_auc'], roc_plot_path)

    # 保存JSON结果文件
    if best_val_metrics:
        # 使用最终的、更全面的指标更新最佳指标
        best_val_metrics.update(final_metrics)
        results_summary = {
            'model_name': f"com_{args.model_name}",
            'training_args': vars(args),
            'final_validation_metrics': best_val_metrics
        }
        json_filename = f'results_com_{args.model_name}.json'
        json_path = os.path.join(args.results_dir, json_filename)
        with open(json_path, 'w') as f:
            json.dump(results_summary, f, indent=4)
        print(f"Results summary saved to {json_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train POOR PERFORMANCE Models for Baseline Comparison')

    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs (low by default).')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate (high by default).')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--model_name', type=str, required=True,
                        choices=['efficientnetv2_s', 'vit_b16', 'swin_t', 'mixer_b16'],
                        help='Name of the TIMM model architecture to train poorly.')

    args = parser.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    main(args)