import os
import torch
import torch.nn as nn
import torch.optim as optim
from config.config import EPOCHS, INTERVAL_SIZE,  DEVICE, MODEL_SAVE_PATH, LR, WEIGHT_DECAY, USE_AMP


def TrainModel(Model, TrainLoader, ValidLoader):
    Criterion = nn.CrossEntropyLoss()

    # AdamW优化器
    Optimizer = optim.AdamW(
        Model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999)
    )
    BestAcc = 0.0  # 全局最佳准确率（百分比）
    Scaler = torch.amp.GradScaler("cuda") if USE_AMP and DEVICE == "cuda" else None

    MaxGradNorm = 0.8  # 限制梯度最大范数，防止爆炸

    # 默认每20轮为一次检查点，若要调整请在config.py修改
    IntervalBestAcc = 0.0  # 每20轮区间内的最佳准确率
    IntervalBestState = None  # 每20轮区间内最佳模型的参数
    IntervalSize = INTERVAL_SIZE  # 区间大小为20轮

    print(f"训练配置：DEVICE={DEVICE} | Batch={TrainLoader.batch_size} | LR={LR}")
    print(f"梯度裁剪：max_norm={MaxGradNorm}")

    for Epoch in range(EPOCHS):
        print(f"\n===== 训练第 {Epoch+1}/{EPOCHS} 轮 =====")
        Model.train()
        TrainLoss = 0.0
        TotalBatches = len(TrainLoader)

        for BatchIdx, (Imgs, Labels) in enumerate(TrainLoader):
            Imgs, Labels = Imgs.to(DEVICE, non_blocking=True), Labels.to(
                DEVICE, non_blocking=True
            )

            Optimizer.zero_grad()

            # 混合精度前向传播
            if USE_AMP and Scaler is not None:
                with torch.amp.autocast("cuda"):
                    Outputs = Model(Imgs)
                    Loss = Criterion(Outputs, Labels)
            else:
                Outputs = Model(Imgs)
                Loss = Criterion(Outputs, Labels)

            # 反向传播、梯度裁剪、优化器更新
            if Scaler:
                Scaler.scale(Loss).backward()
                # 梯度裁剪（先缩放再裁剪，AMP兼容）
                Scaler.unscale_(Optimizer)
                torch.nn.utils.clip_grad_norm_(Model.parameters(), MaxGradNorm)
                Scaler.step(Optimizer)
                Scaler.update()
            else:
                Loss.backward()
                torch.nn.utils.clip_grad_norm_(Model.parameters(), MaxGradNorm)
                Optimizer.step()

            # 打印进度
            TrainLoss += Loss.item()
            if BatchIdx % 5 == 0:
                AvgLoss = TrainLoss / (BatchIdx + 1)
                Total = (
                    torch.cuda.get_device_properties(0).total_memory
                    / 1024
                    / 1024
                    / 1024
                    if DEVICE == "cuda"
                    else 0
                )
                print(f"批次 {BatchIdx}/{TotalBatches} | 损失：{AvgLoss:.4f}")

        # 验证
        Model.eval()
        Correct = 0
        Total = 0
        with torch.no_grad():
            for Imgs, Labels in ValidLoader:
                Imgs, Labels = Imgs.to(DEVICE), Labels.to(DEVICE)
                Outputs = Model(Imgs)
                _, Predicted = torch.max(Outputs.data, 1)
                Total += Labels.size(0)
                Correct += (Predicted == Labels).sum().item()

        ValidAcc = (Correct / Total) * 100
        print(f"验证集准确率：{ValidAcc:.2f}%")

        # 若不存在，自动创建模型保存目录
        ModelDir = os.path.dirname(MODEL_SAVE_PATH)
        if not os.path.exists(ModelDir):
            os.makedirs(ModelDir)

        # 获取当前20轮区间内的最佳模型
        if ValidAcc > IntervalBestAcc:
            IntervalBestAcc = ValidAcc
            IntervalBestState = Model.state_dict()  # 保存当前区间最优参数

        # 每20轮结束，保存该区间内最好的模型
        if (Epoch + 1) % IntervalSize == 0:
            # 计算区间范围（如1-20、21-40）
            IntervalStart = (Epoch + 1) - IntervalSize + 1
            IntervalEnd = Epoch + 1
            # 保存区间最优模型
            IntervalModelPath = os.path.join(
                ModelDir,
                f"model_interval_{IntervalStart}-{IntervalEnd}_best_acc_{IntervalBestAcc:.2f}%.pth",
            )
            torch.save(IntervalBestState, IntervalModelPath)
            print(
                f"第{IntervalStart}-{IntervalEnd}轮区间最优模型已保存：{IntervalModelPath}"
            )
            # 重置区间记录
            IntervalBestAcc = 0.0
            IntervalBestState = None

        # 全局最佳准确率模型保存
        if ValidAcc > BestAcc:
            BestAcc = ValidAcc
            BestModelPath = os.path.join(
                ModelDir, f"model_best_acc_{BestAcc:.2f}%.pth"
            )
            torch.save(Model.state_dict(), BestModelPath)
            print(f"最优模型保存（准确率：{BestAcc:.2f}%）")

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print(f"\n训练完成！最终最优准确率：{BestAcc:.2f}%")
    return Model