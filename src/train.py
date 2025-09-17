# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import argparse
import os
from tqdm import tqdm
import numpy as np
from dataset import get_dataloaders
# 确保从我们最新版本的 models.py 中导入
from models import create_resnet50_cbam
from utils import save_checkpoint, load_checkpoint, plot_loss_curves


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

    def __call__(self, val_loss, model, optimizer, epoch):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_best_model(val_loss, model, optimizer, epoch)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_best_model(val_loss, model, optimizer, epoch)
            self.counter = 0

    def save_best_model(self, val_loss, model, optimizer, epoch):
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model to {self.path} ...')
        torch.save({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_val_loss': self.val_loss_min,
        }, self.path)
        self.val_loss_min = val_loss


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss, correct_preds, total_preds = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f"Training", leave=False)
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
    model.eval()
    running_loss, correct_preds, total_preds = 0.0, 0, 0
    pbar = tqdm(val_loader, desc="Validating", leave=False)
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_preds += torch.sum(preds == labels.data)
            total_preds += inputs.size(0)
            pbar.set_postfix(loss=loss.item())
    epoch_loss = running_loss / total_preds
    epoch_acc = correct_preds.float() / total_preds
    return epoch_loss, epoch_acc.item()


def main(args):
    # ---- 1. 初始化和设置 ----
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}.")

    # 定义阶段边界
    PHASE1_END = args.phase1_epochs
    PHASE2_END = args.phase1_epochs + args.phase2_epochs

    print("Loading data...")
    train_loader, val_loader, _, _ = get_dataloaders(
        args.data_dir, args.batch_size, args.image_size, args.num_workers
    )

    print("Creating model...")
    model = create_resnet50_cbam(  # 这里我们使用标准模型进行演示，也可替换为高级模型
        num_classes=args.num_classes,
        pretrained=args.pretrained,
        use_cbam=args.use_cbam,
        dropout_p=args.dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = None
    scheduler = None
    early_stopping = None

    # ---- 2. 统一训练循环 ----
    train_losses, val_losses = [], []
    print("Starting phased training...")
    for epoch in range(args.epochs):
        # ---- 阶段转换逻辑 ----
        if epoch == 0:
            # --- 阶段 1: 只训练分类头 ---
            print("\n" + "=" * 50)
            print(f"--- Starting Phase 1 (Epochs 1-{PHASE1_END}): Training Classifier Head ---")
            print("=" * 50)
            for param in model.parameters():
                param.requires_grad = False
            for param in model.fc.parameters():
                param.requires_grad = True

            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                    lr=args.lr, weight_decay=args.weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=PHASE1_END, eta_min=args.lr * 0.01)

        elif epoch == PHASE1_END:
            # --- 阶段 2: 解冻 layer4 ---
            print("\n" + "=" * 50)
            print(f"--- Starting Phase 2 (Epochs {PHASE1_END + 1}-{PHASE2_END}): Fine-tuning Layer 4 ---")
            print("=" * 50)
            for param in model.layer4.parameters():
                param.requires_grad = True

            optimizer = optim.AdamW([
                {'params': model.fc.parameters(), 'lr': args.lr / 5},
                {'params': model.layer4.parameters(), 'lr': args.lr / 25}
            ], weight_decay=args.weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=args.lr * 0.01)

        elif epoch == PHASE2_END:
            # --- 阶段 3: 解冻所有层 ---
            print("\n" + "=" * 50)
            print(f"--- Starting Phase 3 (Epochs {PHASE2_END + 1}-{args.epochs}): Full Model Fine-tuning ---")
            print("=" * 50)
            for param in model.parameters():
                param.requires_grad = True

            optimizer = optim.AdamW([
                {'params': model.fc.parameters(), 'lr': args.lr / 25},
                {'params': model.layer4.parameters(), 'lr': args.lr / 50},
                {'params': model.layer3.parameters(), 'lr': args.lr / 100},
                {'params': model.layer1.parameters(), 'lr': args.lr / 200},  # 包括 layer2, conv1, bn1
            ], weight_decay=args.weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=(args.epochs - PHASE2_END), eta_min=1e-7)

            # 只在最后阶段激活早停
            best_model_name = 'model_best_phased_cbam.pth.tar' if args.use_cbam else 'model_best_phased_nocbam.pth.tar'
            best_model_path = os.path.join(args.checkpoint_dir, best_model_name)
            early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=best_model_path)

        # ---- 训练和验证 ----
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # ---- 日志打印 ----
        epoch_mins = (time.time() - start_time) / 60
        print(f'Global Epoch: {epoch + 1:02}/{args.epochs} | Time: {epoch_mins:.2f}m')
        print(f'\tTrain Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
        print(f'\t Val. Loss: {val_loss:.4f} |  Val. Acc: {val_acc * 100:.2f}%')
        print(f'\t LR: {optimizer.param_groups[0]["lr"]:.6f}')

        # ---- 早停和保存 (仅在第三阶段) ----
        if epoch >= PHASE2_END:
            early_stopping(val_loss, model, optimizer, epoch)
            if early_stopping.early_stop:
                print("Early stopping triggered in Phase 3.")
                break

    # ---- 3. 训练结束 ----
    plot_name = 'loss_curve_phased_training.png'
    plot_loss_curves(train_losses, val_losses, save_path=os.path.join(args.results_dir, plot_name))
    print("Phased training finished.")
    if early_stopping:
        print(f"Best model saved at: {early_stopping.path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phased Training for Pneumonia Classification')
    # 基本参数
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=2)

    # 训练策略参数
    parser.add_argument('--epochs', type=int, default=35, help='Total number of training epochs across all phases.')
    parser.add_argument('--phase1_epochs', type=int, default=5, help='Epochs for training the head.')
    parser.add_argument('--phase2_epochs', type=int, default=15, help='Epochs for training head + layer4.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate for the classifier head.')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience for the final phase.')

    # 模型和正则化参数
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--use_cbam', action='store_true', default=True)
    parser.add_argument('--no_cbam', action='store_false', dest='use_cbam')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.5)

    args = parser.parse_args()
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)

    main(args)