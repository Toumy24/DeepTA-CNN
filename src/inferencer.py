import json
from PIL import Image
import torch
import torchvision.transforms as transforms
from config.config import DEVICE, LABEL_MAP_PATH

# 推理
def InferImage(ImgPath, Model):
    # 加载类别映射（学名->索引）
    with open(LABEL_MAP_PATH, "r") as f:
        LabelMap = json.load(f)
    # 反向映射（索引->学名）
    IdxToLabel = {int(Idx): Name for Idx, Name in LabelMap.items()}

    # 加载图片
    Img = Image.open(ImgPath).convert("RGB")  # 统一转为RGB
    Transform = transforms.Compose( # 处理图片（与验证集相同）
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ImgTensor: torch.Tensor = Transform(Img).unsqueeze(0).to(DEVICE)

    # 预测部分
    Model.eval()  # 切换到推理模式
    with torch.no_grad():
        Outputs = Model(ImgTensor)
        Probs = torch.softmax(Outputs, dim=1)  # 转为概率
        MaxProb, PredIdx = torch.max(Probs, dim=1)
    PredIdx = PredIdx.item()  # 转为整数索引

    # 映射为学名
    PredLabel = IdxToLabel.get(PredIdx, "未知类别")
    return {
        "animal_name": PredLabel,  # 预测的动物学名
        "confidence": round(MaxProb.item(), 4),  # 置信度
    }