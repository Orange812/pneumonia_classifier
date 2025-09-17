# src/dataset.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os


def get_transforms(image_size=224):
    """定义图像预处理/增强策略"""
    train_transforms = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomRotation(20),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=5),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),  # 增强色彩抖动
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_test_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return train_transforms, val_test_transforms


def get_dataloaders(data_dir, batch_size=32, image_size=224, num_workers=4, val_split=0.15):
    """创建并返回数据加载器，并从训练集中划分验证集"""
    train_transforms, val_test_transforms = get_transforms(image_size)

    data_path = os.path.join(data_dir, 'chest_xray')
    train_dir_orig = os.path.join(data_path, 'train')
    test_dir = os.path.join(data_path, 'test')

    if not os.path.exists(train_dir_orig) or not os.path.exists(test_dir):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please download and place it correctly.")

    # 1. 加载整个原始训练集 (使用训练变换)
    full_train_dataset = datasets.ImageFolder(train_dir_orig, transform=train_transforms)

    # 2. 划分训练集和验证集
    full_train_len = len(full_train_dataset)
    val_len = int(full_train_len * val_split)
    train_len = full_train_len - val_len

    print(
        f"Splitting original train set ({full_train_len}) into new train set ({train_len}) and validation set ({val_len}).")

    # 设置随机种子以确保划分可复现
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset_temp = random_split(full_train_dataset, [train_len, val_len], generator=generator)


    val_dataset = torch.utils.data.Subset(full_train_dataset, val_dataset_temp.indices)

    val_dataset.dataset = datasets.ImageFolder(train_dir_orig, transform=val_test_transforms)

    full_train_dataset_val_transforms = datasets.ImageFolder(train_dir_orig, transform=val_test_transforms)
    train_dataset, _ = random_split(full_train_dataset, [train_len, val_len], generator=generator)
    _, val_dataset = random_split(full_train_dataset_val_transforms, [train_len, val_len], generator=generator)

    # 4. 加载测试集
    test_dataset = datasets.ImageFolder(test_dir, transform=val_test_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    class_names = full_train_dataset.classes
    print(f"Classes found: {class_names}")
    print(f"New Train dataset size: {len(train_dataset)}")
    print(f"New Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    return train_loader, val_loader, test_loader, class_names