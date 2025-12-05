import os
import torch

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 绝对路径
TRAIN_DATA_PATH = os.path.join(ROOT_DIR, "data", "train")
VALID_DATA_PATH = os.path.join(ROOT_DIR, "data", "valid")
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models", "model_interval_41-60_best_acc_88.00%.pth")  # 模型路径
LABEL_MAP_PATH = os.path.join(ROOT_DIR, "models", "label_map.json")  # 类别的键值对映射存储
DATA_ROOT = "./data" # 训练集路径


NUM_CLASSES = None  # 自动获取（类别数）


# 训练配置
BATCH_SIZE = 64  # 堆叠层数
EPOCHS = 60  # 训练轮数
INTERVAL_SIZE = 20 # 设置每多少轮保存一次区间内准确率最高的模型
LR = 1.5e-4  # 学习率（1e-4~2e-4间较好），太大发生震荡不收敛，太小收敛慢
WEIGHT_DECAY = 3e-4  # 权重衰减
USE_AMP = True  # AMP混合精度开关（优化gpu占用和训练速度）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 训练设备
NUM_WORKERS = 0 # 训练子进程数，Windows设0（兼容性问题，若训练特别慢再提高）；若cpu为八核，Linux可改4

if DEVICE == "cuda":  # 榨干显存，提升训练效率
    # 矩阵运算TF32开关，消耗显存提升性能
    # 精度接近FP32，速度接近FP16
    # 仅30/40系及以上的显卡支持，显卡型号老的可以选择关闭
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # cuDNN自动选择最优卷积算法
    torch.backends.cudnn.benchmark = True  # 每次输入尺寸固定时，自动选择最快算法
    torch.backends.cudnn.deterministic = False  # 允许非确定性算法，提升性能

    # 清空缓存
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"\n  训练配置：")
    print(f"- Batch Size：{BATCH_SIZE} | 学习率：{LR} | 轮数：{EPOCHS}")
    print(f"- 设备：{DEVICE} | 混合精度：{USE_AMP}")
    print(f"- 训练集路径：{TRAIN_DATA_PATH}（存在：{os.path.exists(TRAIN_DATA_PATH)}）")
