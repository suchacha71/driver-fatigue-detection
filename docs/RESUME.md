# Resume Version

## Project title

Driver Fatigue Detection System Based on Computer Vision and Deep Learning

## Chinese resume bullets

- 基于 Python、OpenCV、MediaPipe 与 PyTorch 构建驾驶员疲劳检测系统，完成数据集构建、模型训练、评估调优和实时摄像头部署的完整闭环。
- 整合 MRL Eye、CEW、YawDD 等公开数据集和自采样本，构建眼睛开闭、打哈欠等状态分类数据，并通过数据增强、类别均衡和训练/验证/测试集划分提升模型泛化能力。
- 训练 MobileNetV3-Small / ResNet18 眼部状态分类模型，输出 Accuracy、Precision、Recall、F1-score 和混淆矩阵，并基于验证集进行学习率调度、早停和阈值调优。
- 设计 EAR、MAR、PERCLOS、连续闭眼时长和头部姿态估计等多特征融合策略，使用滑动时间窗口实现正常、轻度疲劳、严重疲劳三级判别。
- 实现实时检测 demo 和 Streamlit 可视化界面，支持摄像头视频流、状态面板、疲劳评分展示和报警逻辑，满足本地实时运行需求。

## English resume bullets

- Built an end-to-end driver fatigue detection system with Python, OpenCV, MediaPipe and PyTorch, covering dataset construction, model training, evaluation, tuning and realtime webcam deployment.
- Integrated public datasets and self-collected samples for eye-state and yawning recognition, with augmentation, class balancing and train/validation/test splits.
- Trained MobileNetV3-Small / ResNet18 classifiers and reported Accuracy, Precision, Recall, F1-score and confusion matrix; improved training stability with learning-rate scheduling, early stopping and threshold tuning.
- Designed a temporal fatigue scoring module using EAR, MAR, PERCLOS, continuous eye-closure duration and head-pose estimation to classify normal, mild-fatigue and severe-fatigue states.
- Implemented a realtime demo and Streamlit dashboard for webcam inference, fatigue score visualization and alert logic.

