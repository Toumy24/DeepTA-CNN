import torch.nn as nn

from config.config import DEVICE

# 残差块，解决在深层的梯度消失问题
class ResBlock(nn.Module):
    def __init__(self, InChannels, OutChannels, Stride=1):
        super().__init__()
        #两个3x3卷积层+批次归一化+ReLU激活函数
        self.conv1 = nn.Conv2d(InChannels, OutChannels, 3, stride=Stride, padding=1)  
        self.bn1 = nn.BatchNorm2d(OutChannels)  
        self.Relu = nn.ReLU()
        self.conv2 = nn.Conv2d(OutChannels, OutChannels, 3, padding=1)  
        self.bn2 = nn.BatchNorm2d(OutChannels)
        
        # 残差连接，减少计算量
        self.shortcut = nn.Sequential()  
        if Stride != 1 or InChannels != OutChannels:
            self.shortcut = nn.Sequential(  
                nn.Conv2d(InChannels, OutChannels, 1, stride=Stride),
                nn.BatchNorm2d(OutChannels)
            )

    def forward(self, X):
        Residual = self.shortcut(X)  
        Out = self.conv1(X)  
        Out = self.bn1(Out)  
        Out = self.Relu(Out)
        Out = self.conv2(Out)  
        Out = self.bn2(Out)  
        Out += Residual
        Out = self.Relu(Out)
        return Out

# 主模型
class AdaptiveCNN(nn.Module):
    def __init__(self, NumClasses):
        super().__init__()
        self.features = nn.Sequential(  
            # 初始卷积块，2个3x3卷积层（3->64通道），卷积后接BatchNorm+ReLU
            # 接池化核2x2，步长为2，特征图尺寸减半
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # 第一组残差块与卷积
            # 残差块64->128通道，步长为2，特征图尺寸减半
            # 1个3x3卷积层，接BatchNorm+ReLU
            ResBlock(64, 128, Stride=2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # 第二组残差块与卷积
            # 原理同上，2个3x3卷积层
            ResBlock(128, 256, Stride=2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # 第三组残差块与卷积
            # 依旧同上原理，2个3x3卷积层
            ResBlock(256, 512, Stride=2),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            # 平均池化层，池化核2x2，步长为2，压缩特征并降低噪声
            nn.AvgPool2d(2),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, NumClasses),
        )

    def forward(self, X):
        X = self.features(X)  
        X = self.adaptive_pool(X)  
        X = X.view(X.size(0), -1)
        X = self.classifier(X)  
        return X

def BuildModel(NumClasses):
    # 构建模型并移至指定设备
    Model = AdaptiveCNN(NumClasses=NumClasses)
    Model = Model.to(DEVICE)
    return Model
