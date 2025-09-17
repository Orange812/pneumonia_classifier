# src/train.py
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
# 导入我们实现TTA需要的模块
import torchvision.transforms.functional as TF

from dataset import get_dataloaders
# 导入我们新的FPN模型创建函数
from models import create_advanced_resnet50_fpn
from utils import save_checkpoint, load_checkpoint, plot_loss_curves


# --- 早停类 (与之前相同) ---
class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoints/checkpoint.pth.tar', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model_state, optimizer_state, epoch):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_best_model(val_loss, model_state, optimizer_state, epoch)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_best_model(val_loss, model_state, optimizer_state, epoch)
            self.counter = 0

    def save_best_model(self, val_loss, model_state, optimizer_state, epoch):
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model to {self.path} ...')
        torch.save({
            'epoch': epoch + 1,
            'state_dict': model_state,
            'optimizer': optimizer_state,
        }, self.path)
        self.val_loss_min = val_loss


# --- 训练函数 (与之前相同) ---
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss, total_preds, correct_preds = 0.0, 0, 0
    pbar = tqdm(train_loader, desc="Training", leave=False)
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


# --- 验证函数 (全新修改：集成了TTA) ---
def validate_one_epoch(model, val_loader, criterion, device):
    """验证一个 epoch 并使用TTA计算详细指标"""
    model.eval()
    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_final_predictions = []
    all_final_probabilities = []

    pbar = tqdm(val_loader, desc="Validating with TTA", leave=False)
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            # --- TTA 逻辑开始 ---
            # 1. 原始图像预测
            outputs_original = model(inputs)

            # 2. 水平翻转图像预测
            inputs_flipped = TF.hflip(inputs)
            outputs_flipped = model(inputs_flipped)

            # 计算两次预测的损失 (主要用于监控, 最终指标基于概率)
            loss_original = criterion(outputs_original, labels)
            loss_flipped = criterion(outputs_flipped, labels)
            loss = (loss_original + loss_flipped) / 2  # 平均损失

            # 将两次预测的 logits 转换为概率
            probs_original = F.softmax(outputs_original, dim=1)
            probs_flipped = F.softmax(outputs_flipped, dim=1)

            # 3. 平均两次预测的概率
            mean_probs = (probs_original + probs_flipped) / 2.0
            # --- TTA 逻辑结束 ---

            # 基于平均后的概率计算最终预测结果
            _, final_preds = torch.max(mean_probs, 1)

            running_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)

            # 收集所有样本的真实标签、最终预测和最终概率
            all_labels.extend(labels.cpu().numpy())
            all_final_predictions.extend(final_preds.cpu().numpy())
            all_final_probabilities.extend(mean_probs[:, 1].cpu().numpy())  # 取正类的概率用于ROC AUC

    # --- 基于TTA的结果计算所有指标 ---
    epoch_loss = running_loss / total_samples
    accuracy = np.mean(np.array(all_final_predictions) == np.array(all_labels))
    precision = precision_score(all_labels, all_final_predictions, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_final_predictions, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_final_predictions, average='binary', zero_division=0)
    try:
        roc_auc = roc_auc_score(all_labels, all_final_probabilities)
    except ValueError:
        roc_auc = 0.5

    metrics = {
        "loss": epoch_loss, "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1_score": f1, "roc_auc": roc_auc
    }
    return metrics


# --- Main 函数 (与之前相同) ---
def main(args):
    # ---- 1. 初始化和设置 ----
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}.")

    print("Loading data...")
    train_loader, val_loader, _, _ = get_dataloaders(
        args.data_dir, args.batch_size, args.image_size, args.num_workers
    )

    print("Creating Advanced ResNet-FPN model...")
    model = create_advanced_resnet50_fpn(
        num_classes=args.num_classes,
        pretrained=args.pretrained,
        drop_path_rate=args.stochastic_depth_prob,
        dropout_p=args.dropout
    ).to(device)

    if args.use_focal_loss:
        print("Warning: FocalLoss not implemented in this script. Falling back to CrossEntropyLoss.")
        criterion = nn.CrossEntropyLoss()
    else:
        print("Using CrossEntropyLoss.")
        criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    best_val_metrics = None

    # ---- 2. 阶段一：只训练FPN和分类头 ----
    print("\n" + "=" * 50)
    print(f"--- Starting Phase 1 (Epochs 1-{args.phase1_epochs}): Training FPN Head ---")
    print("=" * 50)

    for param in model.fpn_backbone.backbone.parameters():
        param.requires_grad = False
    for param in model.fpn_backbone.fpn.parameters():
        param.requires_grad = True
    for param in model.classifier_head.parameters():
        param.requires_grad = True

    optimizer_head = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(args.phase1_epochs):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_head, device)
        # 在第一阶段，我们只做基础验证，TTA的开销较大，可以只在第二阶段使用
        # 为了简单起见，我们在这里也使用TTA，但要知道这会减慢速度
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_metrics["loss"])

        epoch_mins = (time.time() - start_time) / 60
        print(f'Phase 1 | Epoch: {epoch + 1:02}/{args.phase1_epochs} | Time: {epoch_mins:.2f}m')
        print(f'\tTrain Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
        print(f'\tVal Loss: {val_metrics["loss"]:.4f} | Val Acc: {val_metrics["accuracy"] * 100:.2f}%')

    # ---- 3. 阶段二：整体微调 ----
    total_finetune_epochs = args.epochs - args.phase1_epochs
    print("\n" + "=" * 50)
    print(f"--- Starting Phase 2 (Epochs {args.phase1_epochs + 1}-{args.epochs}): Full Model Fine-tuning ---")
    print("=" * 50)

    for param in model.parameters():
        param.requires_grad = True

    optimizer_finetune = optim.AdamW([
        {'params': model.fpn_backbone.backbone.parameters(), 'lr': args.lr / 20},
        {'params': model.fpn_backbone.fpn.parameters(), 'lr': args.lr / 2},
        {'params': model.classifier_head.parameters(), 'lr': args.lr}
    ], weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_finetune, T_max=total_finetune_epochs, eta_min=1e-7)

    best_model_path = os.path.join(args.checkpoint_dir, f'model_best_fpn_tta.pth.tar')
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=best_model_path)

    for epoch in range(total_finetune_epochs):
        global_epoch = epoch + args.phase1_epochs
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_finetune, device)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)

        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_metrics["loss"])

        if best_val_metrics is None or val_metrics["loss"] < best_val_metrics["loss"]:
            best_val_metrics = val_metrics
            best_val_metrics['epoch'] = global_epoch + 1

        epoch_mins = (time.time() - start_time) / 60
        print(
            f'Phase 2 | Epoch: {epoch + 1:02}/{total_finetune_epochs} | Global Epoch: {global_epoch + 1} | Time: {epoch_mins:.2f}m')
        print(f'\tTrain Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
        print(
            f'\tVal Loss: {val_metrics["loss"]:.4f} | Val Acc: {val_metrics["accuracy"] * 100:.2f}% | Precision: {val_metrics["precision"]:.4f} | Recall: {val_metrics["recall"]:.4f} | F1: {val_metrics["f1_score"]:.4f} | AUC: {val_metrics["roc_auc"]:.4f}')
        print(f'\tCurrent LR: {optimizer_finetune.param_groups[0]["lr"]:.6f}')

        early_stopping(val_metrics["loss"], model.state_dict(), optimizer_finetune.state_dict(), global_epoch)
        if early_stopping.early_stop:
            print("Early stopping triggered in Phase 2.")
            break

    # ---- 4. 训练结束，保存结果 ----
    plot_name = 'loss_curve_Group5.png'
    plot_loss_curves(train_losses, val_losses, save_path=os.path.join(args.results_dir, plot_name))
    print("FPN model training with TTA finished.")

    if best_val_metrics:
        results_summary = {
            'model_name': 'advanced_resnet50_fpn_tta',
            'training_args': vars(args),
            'best_validation_metrics': best_val_metrics
        }
        json_filename = 'results_advanced_resnet50_fpn_tta.json'
        json_path = os.path.join(args.results_dir, json_filename)
        with open(json_path, 'w') as f:
            json.dump(results_summary, f, indent=4)
        print(f"Best metrics summary saved to {json_path}")
    else:
        print("No best metrics recorded.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Advanced ResNet-FPN for Pneumonia Classification')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=40, help='Total number of training epochs.')
    parser.add_argument('--phase1_epochs', type=int, default=10, help='Epochs for training the FPN head.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate for the new layers.')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience for the fine-tuning phase.')
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--stochastic_depth_prob', type=float, default=0.2)
    parser.add_argument('--use_focal_loss', action='store_true', help='Use Focal Loss instead of CrossEntropyLoss')

    args = parser.parse_args()
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
    if not os.path.exists(args.results_dir):
        os.makedirs(args.results_dir)

    main(args)