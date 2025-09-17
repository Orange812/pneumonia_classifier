# src/evaluate.py
import torch
import numpy as np
import argparse
import os
from tqdm import tqdm

from dataset import get_dataloaders
from models import create_resnet50_cbam
from utils import load_checkpoint, plot_confusion_matrix, plot_roc_curve, calculate_metrics, save_metrics


def evaluate_model(model, test_loader, device):
    """在测试集上评估模型"""
    model.eval()  # 设置为评估模式
    all_labels = []
    all_preds = []
    all_scores = []  # 存储 PNEUMONIA 类别的分数用于 ROC

    pbar = tqdm(test_loader, desc="Evaluating", leave=False)
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            scores = torch.softmax(outputs, dim=1)[:, 1]  # PNEUMONIA 的概率 (假设 PNEUMONIA 是第 1 类)
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_scores)


def main(args):
    # ---- 设备选择 ----
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon GPU (MPS).")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using {device}.")

    # ---- 数据加载 ----
    print("Loading test data...")
    _, _, test_loader, class_names = get_dataloaders(
        args.data_dir,
        args.batch_size,
        args.image_size,
        args.num_workers
    )

    # ---- 模型创建 ----
    print("Creating model...")
    model = create_resnet50_cbam(
        num_classes=args.num_classes,
        pretrained=False,  # 评估时不需要预训练，我们会加载权重
        use_cbam=args.use_cbam  # 确保加载与训练时一致的模型
    ).to(device)

    # ---- 加载最佳模型 ----
    checkpoint_name = 'model_best.pth.tar'  # 默认加载最好的
    # 根据 use_cbam 选择正确的检查点文件
    if args.checkpoint_path:
        checkpoint_path = args.checkpoint_path
    else:
        base_name = 'model_best_cbam.pth.tar' if args.use_cbam else 'model_best_nocbam.pth.tar'
        # 我们修改 utils.save_checkpoint, 让 model_best 也带上 cbam 标志
        # 或者，我们直接加载 train.py 保存的 model_best.pth.tar，但需要知道它是哪个配置
        # 为了清晰，我们假设 train.py 会保存为 'model_best_cbam.pth.tar' 或 'model_best_nocbam.pth.tar'
        # 为此，需要稍微修改 utils.py 的 save_checkpoint 或 train.py 的保存逻辑。
        # 这里简单起见，我们假设 train.py 保存的 model_best.pth.tar 就是我们想要的
        # 在实际操作中，最好给最佳模型也加上 cbam/nocbam 标识
        checkpoint_path = os.path.join(args.checkpoint_dir, 'model_best.pth.tar')  # 需要确认这个文件是 cbam 还是 no_cbam
        print(f"Warning: Loading 'model_best.pth.tar'. Ensure it matches --use_cbam={args.use_cbam}")

    loaded_data = load_checkpoint(checkpoint_path, model)
    if not loaded_data:
        print("Could not load model. Exiting.")
        return
    model, _, _, _ = loaded_data
    model = model.to(device)  # 确保模型在正确的设备上

    # ---- 执行评估 ----
    print("Evaluating model...")
    y_true, y_pred, y_scores = evaluate_model(model, test_loader, device)

    # ---- 计算并保存指标 ----
    metrics = calculate_metrics(y_true, y_pred, y_scores)
    print("\n--- Evaluation Metrics ---")
    for key, value in metrics.items():
        print(f"{key.capitalize()}: {value:.4f}")
    print("------------------------\n")

    metrics_name = 'metrics_cbam.json' if args.use_cbam else 'metrics_nocbam.json'
    save_metrics(metrics, save_path=os.path.join(args.results_dir, metrics_name))

    # ---- 绘制并保存结果 ----
    suffix = '_cbam' if args.use_cbam else '_nocbam'
    plot_confusion_matrix(y_true, y_pred, class_names,
                          save_path=os.path.join(args.results_dir, f'confusion_matrix{suffix}.png'))
    plot_roc_curve(y_true, y_scores, save_path=os.path.join(args.results_dir, f'roc_curve{suffix}.png'))

    print("Evaluation finished. Results saved.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate ResNet-50 + CBAM Model')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to the dataset directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory where checkpoints are saved')
    parser.add_argument('--results_dir', type=str, default='results', help='Directory to save evaluation results')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Specific path to the checkpoint file (overrides default)')
    parser.add_argument('--image_size', type=int, default=224, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of classes')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers for DataLoader')
    parser.add_argument('--use_cbam', action='store_true', default=True, help='Evaluate model with CBAM')
    parser.add_argument('--no_cbam', action='store_false', dest='use_cbam', help='Evaluate model without CBAM')

    args = parser.parse_args()
    main(args)