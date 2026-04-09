# BUTD_model 项目Wiki

## 项目概述

BUTD_model是一个基于PyTorch实现的图像字幕生成模型，实现了论文[Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering](https://openaccess.thecvf.com/content_cvpr_2018/html/Anderson_Bottom-Up_and_Top-Down_CVPR_2018_paper.html)中的核心思想，并集成了[Self-critical Sequence Training for Image Captioning](https://openaccess.thecvf.com/content_cvpr_2017/html/Rennie_Self-Critical_Sequence_Training_CVPR_2017_paper.html)中的SCST训练方法。

该项目的特点是代码清晰易懂，便于学习和扩展，支持两种特征提取方式：基于网格的特征和基于区域的特征。

## 目录结构

```
/workspace/
  ├── method_figs/        # 方法相关的图片
  ├── models/             # 模型定义
  │   ├── encoder.py      # 图像特征编码器
  │   └── decoder.py      # 字幕生成解码器
  ├── self_critical/      # SCST训练相关代码
  ├── dataloader.py       # 数据加载器
  ├── eval.py             # 模型评估
  ├── opts.py             # 参数设置
  ├── preprocess.py       # 数据预处理
  ├── test.py             # 模型测试
  ├── train.py            # 模型训练
  ├── README.md           # 项目说明
  └── LICENSE             # 许可证
```

## 环境要求

- Python 3.7
- PyTorch 1.3.1

## 核心模块

### 1. 编码器 (Encoder)

编码器负责从图像中提取特征，使用预训练的ResNet-101网络。

**主要功能**：
- 加载预训练的ResNet-101模型
- 对输入图像进行预处理（归一化等）
- 提取全局特征（fc）和局部特征（att）

**关键类**：
- `ResNet`：继承自torchvision的ResNet，修改了池化层和卷积层的 stride
- `Encoder`：封装了ResNet，提供图像特征提取功能

### 2. 解码器 (Decoder)

解码器负责将图像特征转换为描述性字幕。

**主要功能**：
- 实现Top-Down Attention机制
- 支持两种训练模式：交叉熵损失（XE）和强化学习（RL）
- 提供beam search解码功能

**关键类**：
- `Attention`：实现注意力机制
- `Decoder`：主解码器类，包含词嵌入、注意力LSTM和语言LSTM
- `XECriterion`：交叉熵损失计算

### 3. 数据加载与预处理

**主要功能**：
- 加载和处理COCO数据集的图像和字幕
- 支持两种特征格式：基于网格的特征和基于区域的特征

**相关文件**：
- `preprocess.py`：数据预处理脚本
- `dataloader.py`：数据加载器

### 4. 训练与评估

**主要功能**：
- 支持两种训练模式：XE预训练和RL微调（SCST）
- 提供模型评估功能，计算BLEU、METEOR、ROUGE_L、CIDEr和SPICE等指标

**相关文件**：
- `train.py`：训练脚本
- `eval.py`：评估脚本
- `test.py`：测试脚本

## 模型架构

![Architecture](file:///workspace/method_figs/Architecture.png)

### 主要流程

1. **Top-Down Attention LSTM 输入**
   ![Formula1](file:///workspace/method_figs/Formula1.png)

2. **注意力计算**
   ![Formula2](file:///workspace/method_figs/Formula2.png)

3. **语言 LSTM 输入**
   ![Formula3](file:///workspace/method_figs/Formula3.png)

## 使用方法

### 1. 数据预处理

1. **提取图像特征**：
   - 基于网格的特征：使用ResNet-101提取
   - 基于区域的特征：使用[bottom-up-attention](https://github.com/peteanderson80/bottom-up-attention)或[ezeli/bottom_up_features_extract](https://github.com/ezeli/bottom_up_features_extract)提取

2. **处理字幕数据**：
   - 使用`preprocess.py`处理COCO字幕数据（从[Karpathy splits](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip)获取）

### 2. 模型训练

1. **设置参数**：
   - 在`opts.py`中调整参数
   - `train_mode`：'xe'用于预训练，'rl'用于微调（+SCST）
   - `learning_rate`：'4e-4'用于xe，'4e-5'用于rl
   - `resume`：从该检查点恢复训练，rl模式下必需

2. **运行训练**：
   ```bash
   python train.py
   ```
   - 检查点保存在`checkpoint`目录
   - 测试结果保存在`result`目录

### 3. 模型测试

1. **使用基于网格的特征训练的模型**：
   ```bash
   python test.py -t model.pth -i image.jpg
   ```

2. **使用基于区域的特征训练的模型**：
   - 首先使用[ezeli/bottom_up_features_extract](https://github.com/ezeli/bottom_up_features_extract)提取图像特征
   - 然后修改`test.py`文件以使用这些特征

## 实验结果

### 评估指标

评估工具：[ezeli/caption_eval](https://github.com/ezeli/caption_eval)

*XE*表示交叉熵损失，*+SCST*表示使用强化学习微调模型（使用CIDEr奖励）。

|特征类型|训练方法|Bleu-1|Bleu-2|Bleu-3|Bleu-4|METEOR|ROUGE_L|CIDEr|SPICE|
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|grid-based|XE|75.4|59.1|45.5|34.8|26.9|55.6|109.3|20.2|
|grid-based|+SCST|78.7|62.5|47.6|35.7|27.2|56.7|119.1|20.7|
|region-based|XE|76.0|59.9|46.4|35.8|27.3|56.2|110.9|20.3|
|region-based|+SCST|79.5|63.6|48.8|36.9|27.8|57.6|123.1|21.4|

### 示例

![COCO_val2014_000000386164](file:///workspace/method_figs/COCO_val2014_000000386164.jpg)

生成的字幕：a bunch of wooden knives on a wooden table.

## 核心API

### Encoder类

```python
class Encoder(nn.Module):
    def __init__(self, resnet101_file):
        # 初始化编码器，加载预训练的ResNet-101模型
        
    def preprocess(self, image):
        # 预处理输入图像
        
    def forward(self, img, att_size=14):
        # 提取图像特征，返回全局特征和局部特征
```

### Decoder类

```python
class Decoder(nn.Module):
    def __init__(self, idx2word, settings):
        # 初始化解码器
        
    def forward(self, *args, **kwargs):
        # 根据模式调用不同的前向传播方法
        
    def forward_xe(self, fc_feats, att_feats, captions, ss_prob=0):
        # 交叉熵训练模式
        
    def forward_rl(self, fc_feats, att_feats, sample_max, max_seq_len):
        # 强化学习训练模式
        
    def sample(self, fc_feat, att_feat, max_seq_len=16, beam_size=3, decoding_constraint=1):
        # 生成字幕
```

### Attention类

```python
class Attention(nn.Module):
    def __init__(self, settings):
        # 初始化注意力模块
        
    def forward(self, h, att_feats, p_att_feats):
        # 计算注意力权重并返回加权特征
```

## 配置参数

### 训练参数

|参数|默认值|说明|
|:---:|:---:|:---|
|train_mode|'xe'|训练模式：'xe'或'rl'|
|learning_rate|4e-4|学习率：xe模式为4e-4，rl模式为4e-5|
|resume|''|从该检查点恢复训练，rl模式下必需|
|max_epochs|50|最大训练轮数|
|batch_size|20|批次大小|
|num_workers|0|数据加载的工作进程数|
|scheduled_sampling_start|0|计划采样开始轮数|
|scheduled_sampling_increase_every|5|计划采样概率增加间隔|
|scheduled_sampling_increase_prob|0.05|计划采样概率增加量|
|scheduled_sampling_max_prob|0.25|计划采样最大概率|

### 解码器参数

|参数|默认值|说明|
|:---:|:---:|:---|
|word_emb_dim|512|词嵌入维度|
|fc_feat_dim|2048|全局特征维度|
|att_feat_dim|2048|局部特征维度|
|feat_emb_dim|512|特征嵌入维度|
|dropout_p|0.5| dropout概率|
|rnn_hid_dim|512|RNN隐藏状态维度|
|att_hid_dim|512|注意力隐藏状态维度|

## 常见问题与解决方案

1. **问题**：训练过程中出现内存不足
   **解决方案**：减小batch_size或使用基于区域的特征（固定36个特征/图像）

2. **问题**：测试基于区域特征训练的模型
   **解决方案**：首先使用[ezeli/bottom_up_features_extract](https://github.com/ezeli/bottom_up_features_extract)提取图像特征，然后修改test.py文件

3. **问题**：评估指标计算错误
   **解决方案**：确保使用正确的评估工具[ezeli/caption_eval](https://github.com/ezeli/caption_eval)

## 扩展与改进

1. **支持其他数据集**：
   - 按照`preprocess.py`中的数据格式处理自定义数据集

2. **改进注意力机制**：
   - 尝试不同的注意力计算方式
   - 增加注意力头数

3. **集成其他特征提取器**：
   - 尝试使用更先进的特征提取网络
   - 融合多种特征

4. **优化解码策略**：
   - 尝试不同的beam search参数
   - 实现集束搜索的变体

## 参考资料

1. [Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering](https://openaccess.thecvf.com/content_cvpr_2018/html/Anderson_Bottom-Up_and_Top-Down_CVPR_2018_paper.html)
2. [Self-critical Sequence Training for Image Captioning](https://openaccess.thecvf.com/content_cvpr_2017/html/Rennie_Self-Critical_Sequence_Training_CVPR_2017_paper.html)
3. [bottom-up-attention](https://github.com/peteanderson80/bottom-up-attention)
4. [ezeli/bottom_up_features_extract](https://github.com/ezeli/bottom_up_features_extract)
5. [ezeli/caption_eval](https://github.com/ezeli/caption_eval)
6. [Karpathy splits](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip)

## 许可证

本项目使用MIT许可证。