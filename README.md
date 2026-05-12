# 内容安全-图像伪造 Lab 实验五

---

## 目录结构

exp5/  
├── 1-face_landmarks.py # 人脸关键点检测  
├── 2-face_emotion.py # 人脸情感检测  
├── 3-face_forgery.py # 静态换脸  
├── 4-face_realtime_swap.py # 实时换脸  
├── Face-X-Ray/  
├──── faceBlending.py # Face-X-Ray检测主文件  
├──── utils.py # 工具函数  
├──── shape_predictor_68_face_landmarks.dat  
├──── database/ # 真实人脸库  
├──── source/ # 待检测伪造图片  
└──── dump/ # 检测输出结果

---

## 环境准备

Python3 + OpenCV + dlib + Deepface

## Dependencies：

```bash
pip install numpy, opencv-python, dlib, deepface, scikit-image, tqdm
```

---

### Task1 人脸关键点实时检测

Dlib 68关键点检测器 shape_predictor_68_face_landmarks.dat
实时调用摄像头，识别人脸并标注68个人脸特征关键点。

```bash
python face_landmarks.py
```

---

### Task2 人脸情感检测

基于Deepface实现人脸情绪\年龄、种族识别，识别情绪包含：happy、sad、neutral、fear、angry、disgust、surprise。  
模型权重自动下载，默认保存至C盘用户目录 ./.deepface/weights/。  
存在问题：模型加载过程卡顿，实时视频存在掉帧现象。

```bash
python face_emotion.py
```

---

### Task3 静态人脸伪造换脸

#### （1）基于dlib实现静态图片换脸。

流程：人脸关键点检测 - 普氏分析人脸对齐 - 人脸掩码提取 - 图像叠加融合 - 颜色校正。  
将待替换人脸图片放置本地目录，修改代码图片路径即可运行。  
模型路径：PREDICTOR_PATH = "./shape_predictor_68_face_landmarks.dat"

```bash
python face_forgery.py
```

---

#### （2）实时人脸伪造换脸

调用摄像头实现实时动态换脸，实时提取人脸关键点，实时完成人脸融合替换。

```bash
python face_realtime_swap.py
```

---

### Task4 Face-X-Ray 人脸伪造检测

使用Face-X-Ray算法检测换脸伪造图片，识别图片是否为人造伪造人脸。
files

- database：真实正常人脸图片文件夹
- source：待检测伪造人脸图片文件夹
- dump：检测结果输出保存文件夹
- faceBlending.py：检测主程序

#### Execute

```bash
python faceBlending.py -sfp=source -fd=database
```
