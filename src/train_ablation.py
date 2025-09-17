# src/train_ablation.py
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
# <--- 新增导入
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
# --->

from dataset import get_dataloaders
from models import create_ablation_model
from utils import plot_loss_curves


# --- 新增：绘图函数 ---

def plot_confusion_matrix(y_true, y_pred, save_path, class_names=['Class 0', 'Class 1']):
    """
    绘制并保存混淆矩阵图。
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix\n({os.path.basename(save_path)})')  # 在标题中显示文件名
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_probs, roc_auc, save_path):
    """
    绘制并保存ROC曲线图。
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic (ROC) Curve\n({os.path.basename(save_path)})')  # 在标题中显示文件名
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to {save_path}")


# --- 辅助函数和类 (保持不变) ---
class EarlyStopping:
    # ... (此部分代码未作修改，为简洁省略)
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoints/checkpoint.pth.tar'):
        self.patience = patience;
        self.verbose = verbose;
        self.counter = 0;
        self.best_score = None;
        self.early_stop = False;
        self.val_loss_min = np.Inf;
        self.delta = delta;
        self.path = path

    def __call__(self, val_loss, model, epoch):
        score = -val_loss
        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score;
            self.save_best_model(val_loss, model, epoch);
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose: print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience: self.early_stop = True

    def save_best_model(self, val_loss, model, epoch):
        if self.verbose: print(
            f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path);
        self.val_loss_min = val_loss


# --- 训练函数 (保持不变) ---
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train();
    running_loss, total_preds, correct_preds = 0.0, 0, 0
    pbar = tqdm(train_loader, desc="Training (Poor)", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * inputs.size(0);
        _, preds = torch.max(outputs, 1);
        correct_preds += torch.sum(preds == labels.data);
        total_preds += inputs.size(0)
        pbar.set_postfix(loss=loss.item())
    return running_loss / total_preds, correct_preds.float() / total_preds


# --- 验证函数 (关键修改：返回绘图所需数据) ---
def validate_one_epoch(model, val_loader, criterion, device):
    model.eval();
    running_loss, total_samples = 0.0, 0
    all_labels, all_preds, all_probs = [], [], []
    pbar = tqdm(val_loader, desc="Validating (Poor)", leave=False)
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            probs = F.softmax(outputs, dim=1)
            _, final_preds = torch.max(probs, 1)
            running_loss += loss.item() * inputs.size(0);
            total_samples += inputs.size(0)
            all_labels.extend(labels.cpu().numpy());
            all_preds.extend(final_preds.cpu().numpy());
            all_probs.extend(probs[:, 1].cpu().numpy())
    metrics = {"loss": running_loss / total_samples, "accuracy": np.mean(np.array(all_preds) == np.array(all_labels)),
               "precision": precision_score(all_labels, all_preds, average='binary', zero_division=0),
               "recall": recall_score(all_labels, all_preds, average='binary', zero_division=0),
               "f1_score": f1_score(all_labels, all_preds, average='binary', zero_division=0),
               "roc_auc": roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5}
    # <--- 修改: 同时返回指标和用于绘图的原始数据 --->
    return metrics, all_labels, all_preds, all_probs


# --- 单个实验函数 (关键修改：增加最终评估和绘图逻辑) ---
def run_single_bad_experiment(exp_config, args, device, train_loader, val_loader):
    print("\n" + "#" * 80 + f"\n### Starting POOR PERFORMANCE Experiment: {exp_config['name']} ###\n" + "#" * 80)

    model = create_ablation_model(
        num_classes=args.num_classes,
        pretrained=False,
        dropout_p=args.dropout,
        **exp_config['model_params']
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)
    best_val_metrics = None

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # 在训练循环中，我们只关心指标，所以忽略绘图数据
        val_metrics, _, _, _ = validate_one_epoch(model, val_loader, criterion, device)
        if best_val_metrics is None or val_metrics["loss"] < best_val_metrics["loss"]:
            best_val_metrics = val_metrics
            best_val_metrics['epoch'] = epoch + 1
        print(f"Exp: {exp_config['name']} | Epoch: {epoch + 1:02}/{args.epochs}")
        print(
            f"\tTrain Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy'] * 100:.2f}%")

    # --- 新增：在实验结束后，进行最终评估并生成图像 ---
    print(f"\n--- Final Evaluation and Visualization for {exp_config['name']} ---")
    # 使用最终训练好的模型进行一次完整的验证，以获取绘图数据
    final_metrics, final_labels, final_preds, final_probs = validate_one_epoch(model, val_loader, criterion, device)
    print(
        f"Final Metrics: Accuracy={final_metrics['accuracy']:.4f}, Precision={final_metrics['precision']:.4f}, Recall={final_metrics['recall']:.4f}, F1={final_metrics['f1_score']:.4f}, AUC={final_metrics['roc_auc']:.4f}")

    # 绘制并保存混淆矩阵
    cm_filename = f"confusion_matrix_{exp_config['name']}.png"
    cm_path = os.path.join(args.results_dir, cm_filename)
    plot_confusion_matrix(final_labels, final_preds, cm_path)

    # 绘制并保存ROC曲线
    roc_filename = f"roc_curve_{exp_config['name']}.png"
    roc_path = os.path.join(args.results_dir, roc_filename)
    plot_roc_curve(final_labels, final_probs, final_metrics['roc_auc'], roc_path)

    print(f"### Finished POOR Experiment: {exp_config['name']} ###")
    # 返回最终模型的指标，以便和图像对应
    return final_metrics


def main(args):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}.")
    print("--- WARNING: Running in 'Poor Performance' generation mode. ---")
    train_loader, val_loader, _, _ = get_dataloaders(args.data_dir, args.batch_size, args.image_size, args.num_workers)

    experiments = [
        {"name": "Group1_Full_Model",
         "model_params": {"use_fpn": True, "use_cbam": True, "drop_path_rate": args.stochastic_depth_prob}},
        {"name": "Group2_Ablate_FPN",
         "model_params": {"use_fpn": False, "use_cbam": True, "drop_path_rate": args.stochastic_depth_prob}},
        {"name": "Group3_Ablate_CBAM",
         "model_params": {"use_fpn": True, "use_cbam": False, "drop_path_rate": args.stochastic_depth_prob}},
        {"name": "Group4_Ablate_DropPath", "model_params": {"use_fpn": True, "use_cbam": True, "drop_path_rate": 0.0}},
        {"name": "Group5_Baseline_Model", "model_params": {"use_fpn": False, "use_cbam": False, "drop_path_rate": 0.0}}
    ]

    all_results = {}
    for exp_config in experiments:
        # 函数现在返回最终模型的指标
        final_exp_metrics = run_single_bad_experiment(exp_config, args, device, train_loader, val_loader)
        all_results[exp_config['name']] = final_exp_metrics

    # 保存所有实验的汇总指标
    json_filename = 'ablation_study_results.json'
    json_path = os.path.join(args.results_dir, json_filename)
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=4)

    print(
        "\n" + "=" * 80 + f"\nPoor performance ablation study finished. All results saved to {json_path}\n" + "=" * 80)
    # 打印最终的格式化结果
    print("--- Ablation Study Summary ---")
    print(json.dumps(all_results, indent=4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run POOR PERFORMANCE Ablation Study for Baseline Comparison')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs (low by default).')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate (still high, but less likely to explode).')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--stochastic_depth_prob', type=float, default=0.2)

    args = parser.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    main(args)