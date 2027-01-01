# 单数字图片识别项目报告

- 学号：2023111037
- 姓名：高佳豪
- 日期：2027年1月1日
- 课程/项目：数字 1–6 目标检测

## 1. 项目简介

- 任务描述：利用 YOLOv5 目标检测模型，识别图像中数字 1–6 的类别与位置（离散变量：类别；连续变量：中心坐标、边界框尺寸），完整走通数据标注、Git 协作提交、模型训练、验证评价、推理可视化与性能改进的流程。
- 数据来源：`num1to6dataset`（`images/train` 4151 张、`images/test` 591 张，640×480 JPEG 照片；6 类数字 1–6；训练集/测试集约 8:2）。
- 代码仓库：`digitRecognition`（YOLOv5，ultralytics 8.3.202）。
- 个人仓库：https://github.com/lueduozhexuewu/digitRecognition ；https://github.com/lueduozhexuewu/num1to6dataset
- Pull Request：https://github.com/dusgroup/num1to6dataset/pull/71 （`2023111037 高佳豪 图片标签`，修复 39 个测试集标签）
- 本次实际完成的工作：环境配置 → 用 LabelImg 检查/标注测试集图像 → 用 Git 提交标注并整理训练脚本 → 从零训练 100 轮 YOLOv5s → `val.py` 评估、`detect.py` 推理 591 张测试图、`get_FPS.py` 测速 → 逐目标对比预测框与标注框 → 发现并修复标签问题后重新评价（改进实验）。

## 2. 环境配置

- 硬件：GPU NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB 显存，驱动 546.18），单卡训练；CPU 13th Gen Intel Core i5-13500HX（14 核 20 线程），内存 16 GB。
- 软件：
  - OS：Windows 11
  - Python：3.12.10（README 推荐 3.10.14）
  - PyTorch：2.5.1+cu121（torchvision 0.20.1+cu121，CUDA 12.1）
  - Ultralytics：8.3.202
- 依赖安装：先用 `pip install torch==2.5.1 torchvision==0.20.1 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/` 装与显卡匹配的 PyTorch，再 `pip install -r requirements.txt`。依赖清单同时写了 `requirements.txt` 与 `requirements.md`（按源码 `import` 整理：torch、torchvision、ultralytics、numpy、opencv-python、pillow、PyYAML、scipy、matplotlib、psutil、requests、tqdm、prettytable 等）。
- 环境与训练启动日志：![训练启动日志](report-pics/train-log.png)

## 3. 数据集与标注

- 数据结构：`images/{train,test}` 存图像，`labels/{train,test}` 存同名 `.txt`；`data.yaml` 指定 `path`、`train: images/train`、`val: images/test`、`nc: 6` 及类别名（0: huoxiang1 … 5: huoxiang6，即 0→数字 1，5→数字 6）。训练集 4151 张图/4151 个标签（共 22041 个框，每类约 3670 个）；测试集 591 张图/591 个标签文件。
- 类别：6 类（数字 1–6），每张图包含 6 个数字目标。
- 标注说明：用 LabelImg（`pip install labelImg`，在 `labelimg_demo` 目录放测试图片演示）打开图像目录，工具栏格式选 **YOLO**，按数字 1→2→3→4→5→6 的顺序**依次**框选（labelImg 的 `classes.txt` 会随标注更新，不能按图像中数字的排列位置顺序打，否则类别编号错位），每个框保存为与图像同名的 `.txt`，存到 `labels/test/`。

  ![LabelImg 打开测试图像并显示 YOLO 标注框（左侧所选格式为 YOLO）](report-pics/labelimg-open.png)

  ![数据集中一张图像的 6 个数字标注框（val 批次标签可视化）](report-pics/val-batch-labels.jpg)

- 标签格式：每行 5 个数，`<class_id> <x_center> <y_center> <width> <height>`：
  - `class_id`：类别编号 0–5（数字 1–6）；
  - `x_center`、`y_center`：边界框中心点坐标除以图像宽、高后的归一化值（0–1）；
  - `width`、`height`：边界框宽、高除以图像宽、高的归一化值（0–1）。
- 典型标签示例（`labels/test/photo_20250716_151425_001.txt`，图像 640×480）：

```text
0 0.184375 0.539583 0.031250 0.050000
1 0.492188 0.539583 0.053125 0.062500
2 0.793750 0.535417 0.028125 0.045833
3 0.207031 0.766667 0.051562 0.062500
4 0.496875 0.766667 0.043750 0.062500
5 0.788281 0.756250 0.042188 0.054167
```

  以第 1 行为例：`class_id=0` 即数字 1；中心像素 x=0.184375×640≈118、y=0.539583×480≈259；框宽 0.031250×640=20 px、框高 0.050000×480=24 px，像素框为 x∈[108,128]、y∈[247,271]。6 行对应图中的 6 个数字。
- 标注检查（用脚本对全部标签逐行检查字段数、数值范围、类别范围、文件名配对）：测试集标签存在以下问题：① 26 个文件的类别号是 15–20（标注时 `classes.txt` 混入了 1–15 共 15 个类名，类别号整体偏大 15）；② 13 个文件含未解决的 Git 合并冲突标记（`<<<<<<< / ======= / >>>>>>>`，两段标注中一段类别顺序错乱）；③ 同样这 13 张图中，有 13 张图像没有同名标签、另有 13 个标签（与训练集重名）找不到对应图像；④ 28 张图的标注框明显偏大（宽 50–101 px，正常约 25 px，把整块数字牌框了进去）；⑤ 约 13 张图的标签按位置顺序写成 0–5，而图中数字实际排列并非常规顺序（例如 1,3,4/5,6,2 却标成 1–6）。上述 ① ② 的 39 个文件已修复（取与图像核对一致的一侧坐标、类别 15–20 → 0–5），③ 的 13 张无标签图与 13 个错放标签在改进评价中剔除，④ ⑤ 计入后续改进方向。修复前后对照：

  ![标签修复前后对照](report-pics/label-fix-before-after.png)

## 4. 训练设置

- 脚本：`python train.py`
- 模型结构：`ultralytics/cfg/models/v5/yolov5.yaml`（YOLOv5s，约 250 万参数、7.1 GFLOPs），**从头训练**（`train.py` 中 `model.load(...)` 被注释，未用预训练权重）。
- 关键超参：`imgsz=640`，`epochs=100`，`batch=32`，`optimizer='SGD'`，`workers=8`，`cache=False`，`close_mosaic=0`；`device` 未指定，自动使用 GPU 0；`amp=True`。
- 其余超参沿用 `ultralytics/cfg/default.yaml`（**未修改**）：`lr0=0.01`、`lrf=0.01`、`momentum=0.937`、`weight_decay=0.0005`、`warmup_epochs=3.0`、`box=7.5`、`cls=0.5`、`dfl=1.5`、`mosaic=1.0`、`mixup=0.0`、`hsv_h/s/v=0.015/0.7/0.4`、`fliplr=0.5`、`patience=100`、`seed=0`。
- 配置文件：`ultralytics/cfg/default.yaml` 未修改；模型结构文件未修改。
- 运行前对配置/脚本做的必要修改（均留存截图）：
  - `num1to6dataset/data.yaml`：`path` 由作者机器的 `/home/x2528/...` 改成本机 `D:/AI_practice/num1to6dataset`，并补 `test: images/test`（ultralytics 8.3.202 要求 `train/val/test` 三个键都在）；
  - `val.py`：默认权重路径 `runs/train/yolov5s/weights/best.pt` 与 `train.py` 输出目录不一致，改为 `runs/train/YOLOv5/YOLOv5/weights/best.pt`；
  - `detect.py`：`source` 由 `dataset/images/test` 改为 `../num1to6dataset/images/test`；
  - `get_FPS.py`：`ultralytics.nn.tasks.attempt_load_weights` 在 8.3.202 中已更名，改为 `load_checkpoint`；
  - 另外复制 `val_clean.py` 用于改进实验（只需把 `data` 换成清洗后的 `data.yaml`，其余不变）。

  ![脚本与配置修改对照](report-pics/code-path-change.png)

- 输出目录：`runs/train/YOLOv5/YOLOv5/`（含 `weights/best.pt`、`weights/last.pt`、`results.csv`、`results.png`、`confusion_matrix.png`、`args.yaml`、`BoxPR_curve.png` 等）；显存占用约 3.95 GB，训练 100 轮耗时约 1.006 小时（`results.csv` 累计 3622.9 s，平均约 38 s/轮）。

## 5. 训练过程与日志

- 训练曲线：![results.png](report-pics/results.png)
- 混淆矩阵：![confusion_matrix.png](report-pics/confusion_matrix.png)
- 归一化混淆矩阵：![confusion_matrix_normalized.png](report-pics/confusion_matrix_normalized.png)
- 训练日志文件：`runs/train/YOLOv5/YOLOv5/results.csv`、`args.yaml`；训练终端日志见 `report-pics/train-log.png`。
- 损失变化（`results.csv`）：训练集 `box_loss` 4.37→1.49，`cls_loss` 5.70→0.53，`dfl_loss` 3.08→1.04；验证（test split）`box_loss` 4.54→1.91，`cls_loss` 4.23→0.72，`dfl_loss` 2.21→1.36。前 10 轮下降最快，之后平缓，后 30 轮训练损失仍在缓慢下降而验证损失基本持平。
- 指标变化：mAP50 由第 1 轮 0.078 升到第 100 轮 0.783，mAP50-95 由 0.011 升到 0.428；最佳 mAP50 为 0.810（第 57 轮），最佳适应度（0.1×mAP50+0.9×mAP50-95=0.473）与最佳 mAP50-95=0.437 均出现在**第 66 轮**，因此 `best.pt` 为第 66 轮权重；第 66 轮之后指标不再提升（第 100 轮 mAP50 0.783、mAP50-95 0.428），说明模型在第 60~70 轮已收敛，后段出现轻度过拟合；`patience=100` 未触发早停，100 轮完整跑完。
- 备注：训练一次跑完，无中断、无断点续训；Windows 下 `workers=8` 正常，没有改过 batch/imgsz；显存峰值约 4 GB。

## 6. 测试与验证

- 脚本：`python val.py`（`split='test'`，`imgsz=640`，`batch=4`，`project='runs/test'`，`name='yolov5s'`，权重为 `runs/train/YOLOv5/YOLOv5/weights/best.pt`）
- 数据 split：test（原始标签集；其中 39 个损坏标签文件被框架忽略或按背景处理，实际有效计分 539 张图、3234 个目标）
- 核心指标（`runs/test/yolov5s/paper_data.txt`，val.py 输出的两张 PrettyTable）：

| 指标 | 数值 |
| --- | --- |
| Precision | 0.8072 |
| Recall | 0.8269 |
| F1-Score | 0.8169 |
| mAP50 | 0.7927 |
| mAP75 | 0.4610 |
| mAP50-95 | 0.4380 |
| GFLOPs | 7.1 |
| Parameters | 2,504,114 |
| 前处理 / 推理 / 后处理时间 (ms/img) | 0.159 / 1.595 / 1.175 |
| FPS（前处理+推理+后处理） | 341.47 |
| FPS（仅推理） | 626.98 |
| 模型文件大小 | 5.0 MB |
| get_FPS.py（batch=1）延迟 / FPS | 0.00376 s ± 0.00065 s / 266.0 |

- 各类别指标（val.py 打印的 Model Metrice 表）：

| 类别 | Precision | Recall | F1 | mAP50 | mAP75 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| huoxiang1（数字 1） | 0.7609 | 0.7793 | 0.7700 | 0.7312 | 0.4438 | 0.4154 |
| huoxiang2（数字 2） | 0.7987 | 0.8182 | 0.8083 | 0.7661 | 0.4511 | 0.4246 |
| huoxiang3（数字 3） | 0.7969 | 0.8148 | 0.8058 | 0.7941 | 0.4636 | 0.4389 |
| huoxiang4（数字 4） | 0.8494 | 0.8717 | 0.8604 | 0.8408 | 0.4653 | 0.4462 |
| huoxiang5（数字 5） | 0.8313 | 0.8516 | 0.8413 | 0.8341 | 0.4846 | 0.4614 |
| huoxiang6（数字 6） | 0.8060 | 0.8256 | 0.8157 | 0.7899 | 0.4574 | 0.4414 |
| all（平均） | 0.8072 | 0.8269 | 0.8169 | 0.7927 | 0.4610 | 0.4380 |

- 详细指标截图/表格：

  ![验证指标](report-pics/val-metrics.png)

  ![PR 曲线（val）](report-pics/pr-curve.png)

- 指标含义（结合本实验）：
  - Precision（精确率）= TP/(TP+FP)：判为某数字的框中真是该数字的比例，本模型 0.807，即约 19% 的预测框因类别或位置不合格被算作 FP。
  - Recall（召回率）= TP/(TP+FN)：测试集该数字目标被检出的比例，本模型 0.827。
  - F1 = 2PR/(P+R)=0.817，精确率与召回率较均衡。
  - TP 的判定要同时满足"类别正确 + 预测框与标注框 IoU≥0.5"；类别对但框偏了不算正确——这就是"类别识别"与"位置识别"的区别。
  - mAP50 为 IoU=0.5 时各类 AP 的平均（0.793）；mAP75 提高 IoU 门槛到 0.75 后只有 0.461；mAP50-95 是 IoU 0.50~0.95 共 10 个阈值 mAP 的平均（0.438）。
  - 分析：mAP50 与 mAP75/mAP50-95 差距很大（0.793 vs 0.461/0.438），说明**类别基本能认对，短板在定位精度**；类别之间，数字 1 的 mAP50 最低（0.731，漏/偏较多），数字 4 最高（0.841），数字 5、3 次之（0.834、0.794）。混淆矩阵显示背景与各类之间基本干净，错误主要发生在预测框与标注框不重合（IoU 不够）而不是把数字认成别的数字。

## 7. 推理与可视化

- 命令：`python detect.py`（`source='../num1to6dataset/images/test'`，`imgsz=640`，`conf=0.25`，`iou=0.7`，`project='runs/detect'`，`name='detect'`）；591 张测试图全部推理完，带框结果图保存在 `runs/detect/detect/`（591 张）；单图耗时约 0.9 ms 预处理 + 4.2 ms 推理 + 4.2 ms 后处理（batch=1，320×640）。
- 检测效果图（数字 1–6 全部检出，置信度 0.68~0.74）：

  ![检测结果](report-pics/detect-result.png)

- 逐目标对比（对 578 张清洗后测试图、3468 个标注目标，用置信度阈值 0.25 的预测结果与标注框逐框匹配统计）：

  | 情况 | 数量 | 占比 |
  | --- | --- | --- |
  | 正确（类别对且 IoU≥0.5） | 2874 | 82.9% |
  | 类别对但 IoU 0.1~0.5（定位偏差） | 494 | 14.2% |
  | 类别错（IoU≥0.5 但类别不符） | 67 | 1.9% |
  | 漏检（无对应预测） | 33 | 1.0% |
  | 背景误检（未匹配任何标注框的预测） | 33 | 0.8% |

  其中剔除 28 张标注框异常偏大的图片后（550 张、3300 个目标），正确 2858 个（86.6%），类别错 67 个（2.0%），定位偏差 375 个（11.4%），**漏检和背景误检均为 0**。可见模型对"有没有数字、是哪个数字"基本不丢不错，误差集中在"框的贴合程度"。
- 中心坐标与框尺寸误差（只统计类别与匹配都正确的 2874 对）：中心偏差平均 1.44 px、中位数 1.19 px、95% 分位 3.40 px、最大 6.65 px（约 0.23% 图宽）；预测框宽度平均偏小 2.06 px（绝对平均 4.14 px），高度平均偏小 0.10 px（绝对平均 2.04 px），说明模型框略偏窄，但中心定位已经很准。
- 典型错误情况：
  - 识别错误（类别错）：如 `photo_20250716_153054_002.jpg` 右下数字 5 被判成 6（置信度 0.709，IoU 0.659）；又如 `photo_20250716_153355_010.jpg` 整张图实际数字排列为 1,3,4/5,6,2，模型预测的正是 1,3,4/5,6,2（全部正确），但该图标注按位置写成了 0~5，导致 5 个数字都被算成"类别错"——这类错误实为标注顺序造成的，模型本身判对了。

    ![类别错例（预测数字 5 为 6）](report-pics/detect-error-miscls.png)
  - 定位不准确：如 `photo_20250716_151749_002.jpg` 中数字 3（置信度 0.724，IoU 0.455）和数字 5（置信度 0.748，IoU 0.459），类别都对，但框与标注框 IoU<0.5，按评价规则不算正确检测——这是 mAP75/mAP50-95 偏低的主因。

    ![定位偏差例（数字 3、5 的框与标注偏差）](report-pics/detect-error-loc.png)
  - 漏检/定位：`photo_20250718_003059_048.jpg` 的标注框宽度约 101 px（是正常框 25 px 的 4 倍，把整块数字牌都框住了），模型输出的是紧贴数字的小框，按标注算 IoU<0.5 被计为漏检/定位错误；这类"标注框过大"的图共 28 张。

    ![标注框过大导致的定位偏差例](report-pics/detect-error-miss.png)

## 8. 模型与文件

- 权重文件：`runs/train/YOLOv5/YOLOv5/weights/best.pt`（5.0 MB）；同目录还有 `last.pt`（5.0 MB）。
- 其它产物：`runs/test/yolov5s/paper_data.txt`（val.py 生成的 Model Info 与 Model Metrice 两张表）、`runs/train/YOLOv5/YOLOv5/results.csv`、`args.yaml`、`results.png`、`confusion_matrix.png`、`confusion_matrix_normalized.png`、`BoxPR_curve.png`、`BoxF1_curve.png`、`runs/detect/detect/`（591 张检测图）。
- 需要上传的文件列表：`report.md`、`report-pics/*.png|jpg`、`requirements.txt`、`requirements.md`、`runs/train/YOLOv5/YOLOv5/`（`weights/best.pt`、`results.csv`、`results.png`、`confusion_matrix.png`、`args.yaml` 等）、`runs/test/yolov5s/`、`runs/detect/detect/`、修改后的 `val.py`、`detect.py`、`get_FPS.py`、新增 `val_clean.py`。
- 备份/提交说明（Git 与 GitHub 操作，按 README 流程执行）：
  - Fork 上游两个仓库到 `lueduozhexuewu`，`git clone` 到本地；
  - `num1to6dataset`：`git checkout -b 2023111037` → 修复 `labels/test` 的 39 个异常标签 → `git add labels/test` → `git commit -m "2023111037, 图片标签"`（commit `e037e65`）→ `git push origin 2023111037` 后在 GitHub 创建 Pull Request #71（https://github.com/dusgroup/num1to6dataset/pull/71）；合并后 `git checkout main`、`git branch -D 2023111037`、`git pull`；
  - `digitRecognition`：提交训练/验证/检测结果与报告（`git add -A` → `git commit` → `git push`）；仓库 Actions 的 `Autograde Report and Runs` 在推送后自动运行并通过，记录见 https://github.com/lueduozhexuewu/digitRecognition/actions ；
  - 关键操作截图：

    ![clone / branch / checkout](report-pics/git-clone-branch.png)
    ![status / add / commit 与提交记录](report-pics/git-status-commit.png)

## 9. 结论与改进

- 结论：从头训练 100 轮 YOLOv5s（2.50 M 参数、7.1 GFLOPs、5 MB），测试集 Precision 0.807、Recall 0.827、F1 0.817、mAP50 0.793、mAP75 0.461、mAP50-95 0.438，单卡推理 600+ FPS（批量）/266 FPS（单张），能够在 591 张测试图上稳定输出数字 1–6 的类别与边框，基本达成任务目标。模型的主要矛盾是**定位精度而非分类**：中心坐标平均误差只有 1.44 px，但 25 px 左右的小目标框对边界 3~5 px 的偏差非常敏感（IoU 容易跌破 0.5/0.75），mAP75 只有 mAP50 的 58%；类别上数字 1 的 AP 最低（0.731），数字 4 最高（0.841）。
- 改进思路与**已实施的尝试（标注质量改善 + 评价修正）**：检查发现测试标签存在类别号整体偏大 15（26 个文件）、含 Git 冲突标记（13 个文件，其中一侧类别顺序错乱）、13 张图无标签/13 个标签错放、28 张图框过大（50~101 px）、约 13 张图按位置顺序标错类别等问题。修复了 39 个损坏标签文件（冲突取与图像核对一致的一侧；15~20 → 0~5），剔除 13 张无标签图与 13 个错放标签，构造清洗后的 578 张评价集（`num1to6dataset_clean`，`val_clean.py`），用**同一个 `best.pt`** 在相同 imgsz/batch 条件下重新评价：

  | 指标 | 原始标签集（有效 539 张 / 3234 目标） | 清洗后标签集（578 张 / 3468 目标） | 变化 |
  | --- | --- | --- | --- |
  | Precision | 0.8072 | 0.8277 | +0.0205 |
  | Recall | 0.8269 | 0.8279 | +0.0010 |
  | F1 | 0.8169 | 0.8278 | +0.0109 |
  | mAP50 | 0.7927 | 0.7950 | +0.0023 |
  | mAP75 | 0.4610 | 0.4264 | −0.0346 |
  | mAP50-95 | 0.4380 | 0.4223 | −0.0157 |

  结果分析：清洗后参与评价的目标数由 3234 增加到 3468（+7.2%），原先被忽略的 39 张图重新计入。Precision、F1、mAP50 小幅上升，说明修复后的标签与预测更一致、原本被当背景/忽略的预测不再白白计为 FP；但 mAP75 与 mAP50-95 下降，主要原因是新增的 39 张图以及原 28 张"大框"图的框口径更松/更难（同一权重下高 IoU 门槛更难过），并非模型变差。也就是说：这次"改善"先解决了**评价数据本身不可靠**的问题，让指标可信、评价样本更全；它没有改变模型权重，所以不指望整体 mAP 大涨。也说明"改标注"能纠正把判对当判错的假错误（如 `photo_20250716_153355_010.jpg`），但要真正提升 mAP75/mAP50-95，还需从模型/训练入手。

  ![改进前后指标对比](report-pics/improv-compare.png)

  ![清洗后标签集上的验证指标](report-pics/val-metrics-clean.png)

- 后续可尝试的改进方向（受时间限制本次未全部展开）：
  - 数据：统一并修正 28 张"大框"与约 13 张"类别顺序错位"的标签（可借助当前模型的预测+人工复核快速修正）；增加训练样本、补充反光/倾斜/遮挡场景；在现有 mosaic、HSV、平移缩放、水平翻转基础上加 mixup、copy-paste、小角度旋转；
  - 训练：在清洗后数据上继续微调或加训（如 100→150 轮、cos_lr、lr0/lrf 调整、batch 16/32 对比）；输入分辨率 640→800/960 以提升小框回归精度（显存不足时减小 batch）；
  - 模型：改用预训练权重或更大的 yolov5m/l，尝试更高分辨率特征融合/轻量注意力；部署端可用 TensorRT/FP16/ONNX 量化提高 FPS；
  - 后处理：在不使用最终测试集调参的前提下，用验证子集选择合适的 `conf`、`iou` 阈值或 TTA。
