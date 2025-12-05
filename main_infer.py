import argparse # 命令行参数库
import torch
import json
import os
from config.config import DEVICE, LABEL_MAP_PATH, MODEL_SAVE_PATH
from src.model import BuildModel
from src.inferencer import InferImage
from src.localization import ENtoCN

def Main():
    Parser = argparse.ArgumentParser() # 创建参数解析器
    Parser.add_argument("--img", required=True, help="测试图片路径") # --img为必要参数
    Args = Parser.parse_args() # 获取参数
    
    # 加载模型
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(f"指定的模型文件不存在！路径：{MODEL_SAVE_PATH}")
    print(f"\n- 准备加载模型：{MODEL_SAVE_PATH} \n")
    
    with open(LABEL_MAP_PATH, "r") as f:
        LabelMap = json.load(f)
    NumClasses = len(LabelMap)
    print(f"- 类别数：{NumClasses} | 类别映射：{LabelMap} \n")
    
    Model = BuildModel(NumClasses=NumClasses)
    try:
        Model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    except Exception as e:
        raise RuntimeError(f"模型权重加载失败，请检查模型文件是否匹配：{e}")
    Model.to(DEVICE)
    print(f"- 模型加载完成（设备：{DEVICE}）")
    
    # 获取参数（路径）的图片，进行推理
    Result = InferImage(Args.img, Model)
    print("\n预测结果")
    print(f"动物学名：{ENtoCN(Result['animal_name'])}")
    print(f"置信度：{Result['confidence']}")

if __name__ == "__main__":
    Main()