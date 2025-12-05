# DeepTA-CNN

## 项目简介

我的中小型规模CNN图像识别实践项目，基于PyTorch实现的深度学习模型，目前解决的方向是不同动物的图像识别。

本项目配备了已经训练好的几个较为优秀的模型，可以直接使用，目前可以识别以下动物：
```
    "Aphelocoma": "西丛鸦",
    "Carduelis": "欧金翅雀",
    "Chicken1": "鸡",
    "Chicken2": "鸡",
    "Emberiza": "黄鹀",
    "Fringilla": "燕雀",
    "Goldfish": "金鱼",
    "Haemorhous": "家朱雀",
    "Jocosus": "红耳鹎",
    "Junco": "暗眼灯草鹀",
    "Migratorius": "旅鸫",
    "Ostrich": "鸵鸟",
    "Passerina": "靛蓝彩鹀",
    "Pica": "喜鹊",
    "Rajiformes1": "鳐",
    "Rajiformes2": "鳐",
    "Shark1": "鲨鱼",
    "Shark2": "鲨鱼",
    "Shark3": "鲨鱼",
    "Tinca": "丁桂鱼"
```
如果有自己的使用需求，请配备自己的训练数据集，并按照数据集格式组织好数据集，然后运行训练程序，即可得到自己的模型。

## 部署指南

### 环境要求
- **Python 3.10+**（推荐使用3.10及以上版本）
- **CUDA 11.7+**
- **Torch 2.0.0+**

可以使用项目根目录下的`check_version.py`检查版本。

### 项目结构
```
DeepTA-CNN/
├── src/                   # 各模块源代码目录
├── models/                # 模型文件目录
├── data/                  # 数据集，你自己准备的数据集放这里
├── README.md              # 项目说明文档
├── main_infer.py          # 推理主程序
├── main_train.py          # 训练主程序
├── requirements.txt       # Python依赖包列表
├── .gitignore             # Git忽略文件
└── setup.py               # 打包配置
```

### 虚拟环境设置（必须）

#### 创建虚拟环境
```bash
# 在项目根目录下执行
python -m venv venv
```

#### 激活虚拟环境

**Windows:**
```bash
# 命令提示符 (CMD)
venv\Scripts\activate

# PowerShell
venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
# bash/zsh
source venv/bin/activate
```

激活成功后，命令行提示符前会显示 `(venv)` 标识，表示已进入虚拟环境。

#### 退出虚拟环境

虚拟环境终端中输入：
```bash
deactivate
```

### 安装依赖

#### 注意：确保在虚拟环境中

激活虚拟环境后，安装项目依赖：

```bash
# 安装requirements.txt中的所有依赖
pip install -r requirements.txt
```

**如果遇到无法安装torch相关依赖，请尝试手动安装，手动安装请前往torch[官网](https://pytorch.org/get-started/locally/)，选择对应CUDA版本，获取安装命令，在虚拟环境中执行**

#### 进行开发模式安装
```bash
# 在虚拟环境中执行
pip install -e .
```

### 如何使用

#### 训练

##### 训练前准备

训练前请先调整自己的参数，参数配置位于`config/config.py`文件中，每个配置都有详细说明。

准备好数据集，并将数据集文件放入`data`目录下，要求`data`下只有两个子目录分别为你的训练集和验证集，每个子目录下有多个类型分类，**注意，训练集和验证集的类型分类文件夹名称必须相同**，类型分类下则是训练图片数据，类似的文件结构如下：
```
data/
├── train/
│   ├── class1/
|   |   ├── img1.jpg
|   |   ├── img2.jpg
|   |   ├── img3.jpg
|   |   ├── ...
|   ├── class3/
│   ├── class2/
│   ├── class3/
│   ├──...
└── val/
    ├── class1/
    ├── class2/
    ├── class3/
    ├──...
```

推荐将数据集图片全部处理为**长宽至少一维是224像素**的图片，且统一图片格式。

##### 运行训练程序

```bash
# 确保已在虚拟环境中
python main_train.py
```

#### 推理

```bash
# 确保已在虚拟环境中
python main_infer.py --img 你的图片路径
```




## 注意事项

**提示**：任何开发或部署操作前，请确保已激活虚拟环境（命令行前显示 `(venv)`）。

**必须使用虚拟环境**，以免发生不必要的路径问题。

