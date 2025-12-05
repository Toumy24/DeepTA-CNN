import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config.config import DEVICE

# 训练集图像处理
def GetTrainTransforms(InputSize=224):
    return transforms.Compose([
        transforms.Resize((256, 256)), # 等比例缩放并裁剪为256x256
        transforms.RandomCrop(InputSize), # 对256x256图像随机裁剪（优化过拟合问题），输出224x224图像
        transforms.RandomHorizontalFlip(p=0.5), # 50%概率对图像进行水平翻转，提高样本多样性
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # 在20%的范围内对图片亮度、对比度、饱和度进行调整，让模型适应不同的色彩、光照的图片
        transforms.ToTensor(), # 转为Tensor张量
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # 归一化处理，数据来源ImageNet百万图像归一化均值、方差参数
    ])

# 验证集图像处理，基本同上
def GetValTransforms(InputSize=224):
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(InputSize),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# 数据处理构建
def BuildDataLoaders(DataRoot, BatchSize, InputSize=224, NumWorkers=0):
    TrainDir = os.path.join(DataRoot, "train")
    ValDir = os.path.join(DataRoot, "valid")
    
    assert os.path.exists(TrainDir), f"训练集路径不存在：{TrainDir}"
    assert os.path.exists(ValDir), f"验证集路径不存在：{ValDir}"
    
    TrainDataset = datasets.ImageFolder(root=TrainDir, transform=GetTrainTransforms(InputSize))
    ValDataset = datasets.ImageFolder(root=ValDir, transform=GetValTransforms(InputSize))
    
    NumClasses = len(TrainDataset.classes)
    print(f"- 数据集加载完成 | 类别数：{NumClasses} | 训练样本数：{len(TrainDataset)} | 验证样本数：{len(ValDataset)}")
    print(f"- 类别列表：{TrainDataset.classes}")
    
    TrainLoader = DataLoader(
        TrainDataset,
        batch_size=BatchSize,
        shuffle=True,
        num_workers=NumWorkers,
        pin_memory=True if DEVICE == "cuda" else False
    )
    ValLoader = DataLoader(
        ValDataset,
        batch_size=BatchSize,
        shuffle=False,
        num_workers=NumWorkers,
        pin_memory=True if DEVICE == "cuda" else False
    )
    
    return TrainLoader, ValLoader, NumClasses