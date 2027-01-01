# 环境依赖（requirements）

> 由项目源码（`train.py`、`val.py`、`detect.py`、`get_FPS.py` 以及 `ultralytics` 包）中 `import` 的第三方库整理，等价文件见 `requirements.txt`。

## 1. 推荐环境

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop，8 GB 显存 |
| Python | 3.10.14（README 推荐）；本机实测 3.12.10 |
| PyTorch | 2.2.2（README 推荐，CUDA 12.1）；本机实测 2.5.1+cu121 |
| torchvision | 0.20.1+cu121（实测） |
| Ultralytics | 8.3.202（实测） |
| CUDA 驱动 | 546.18（向下兼容 cu121 wheel） |

## 2. 第三方库清单

| 库 | 版本（实测） | 用途 |
| --- | --- | --- |
| torch | 2.5.1+cu121 | 深度学习框架 |
| torchvision | 0.20.1+cu121 | 视觉算子 / 预训练模型 |
| ultralytics | 8.3.202 | YOLOv5 训练、验证、推理框架 |
| ultralytics-thop | 2.2.7 | GFLOPs / 参数量统计 |
| numpy | 2.6.0 | 数组计算 |
| opencv-python | 5.1.0.95 | 图像读取与处理 |
| pillow | 13.0.0 | 图像读写 |
| PyYAML | 6.0.5 | 读取 `data.yaml` / `args.yaml` |
| scipy | 1.18.1 | 数值计算 |
| matplotlib | 3.11.2 | 绘制训练曲线、混淆矩阵 |
| psutil | 7.2.2 | 系统资源状态 |
| requests | 2.34.2 | 网络请求（下载权重等） |
| tqdm | 4.70.2 | 进度条 |
| prettytable | 3.19.0 | `val.py` 打印指标表格 |

## 3. 安装方法

```bash
# 1) 安装与显卡匹配的 PyTorch（CUDA 12.1）
pip install torch==2.5.1 torchvision==0.20.1 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/

# 2) 安装其余依赖
pip install -r requirements.txt
```

> 说明：`get_FPS.py` 原文件从 `ultralytics.nn.tasks` 导入 `attempt_load_weights`，在 ultralytics 8.3.202 中该函数已更名为 `load_checkpoint`，本次已改为 `model, _ckpt = load_checkpoint(weights, device=device, fuse=True)` 后运行。
