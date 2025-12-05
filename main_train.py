import torch
from config.config import BATCH_SIZE, DATA_ROOT, NUM_WORKERS
from src.data_loader import BuildDataLoaders
from src.model import BuildModel
from src.trainer import TrainModel

def Main():
    # 加载数据
    TrainLoader, ValLoader, NumClasses = BuildDataLoaders(
        DataRoot=DATA_ROOT,
        BatchSize=BATCH_SIZE,
        NumWorkers=NUM_WORKERS
    )
    
    # 构建模型
    Model = BuildModel(NumClasses=NumClasses)
    
    # 开始训练
    TrainModel(Model, TrainLoader, ValLoader)

if __name__ == "__main__":
    # 验证CUDA
    if torch.cuda.is_available():
        print(f"使用GPU训练 | 设备：{torch.cuda.get_device_name(0)}")
    else:
        print("将使用CPU训练")
    Main()