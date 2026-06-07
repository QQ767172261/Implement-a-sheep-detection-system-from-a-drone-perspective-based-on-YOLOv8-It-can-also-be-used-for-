基于YOLO11的无人机视角下羊群检测系统![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5e5849f8bed546848030cdac1de82692.png)

@[toc]
以下文字及代码仅供参考学习。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0909867f69534e808f647a68291a126e.png)



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/52415c15828042008e58bf4f089ad24c.png)

### **无人机羊群检测数据集（YOLO格式）**

| **项目** | **内容** |
|----------|----------|
| **数据集名称** | 无人机羊群检测数据集 |
| **图像总数** | 4,133 张（2893 + 826 + 414） |
| **数据来源** | 无人机航拍图像 |
| **检测类别** | `sheep`（羊），共 1 类 |
| **标注格式** | YOLO `.txt` 格式（每张图像对应一个标签文件） |
| **坐标格式** | 归一化中心坐标（`class_id center_x center_y w h`） |
| **数据划分** | 已划分为训练集、验证集、测试集 |
| **使用方式** | 可直接用于 YOLO 系列模型（如 YOLOv5、YOLOv8）训练与评估 |

---

### **数据集划分表**

| 数据集类型 | 图像数量 | 占比 |
|------------|----------|------|
| **训练集（Train）** | 2,893 张 | ~69.9% |
| **验证集（Val）** | 826 张 | ~20.0% |
| **测试集（Test）** | 414 张 | ~10.0% |
| **总计** | 4,133 张 | 100% |

---

### **类别信息**

| 类别编号 | 类别名称 | 说明 |
|----------|----------|------|
| 0 | sheep（羊） | 牧场或野外场景中的羊群，通常为小目标、密集分布 |

---

### **数据集特点**

- ✅ **真实航拍场景**：基于无人机拍摄，包含不同地形、光照和羊群密度  
- ✅ **小目标检测**：羊在图像中占比小，适合用于小目标检测研究  
- ✅ **YOLO格式**：无需转换，可直接用于主流目标检测框架训练  
- ✅ **完整划分**：提供明确的训练、验证、测试集，便于模型评估  

---

> 📌 适用于智慧牧业、野生动物监测、无人机巡检等AI应用。

构建一个基于YOLOv11（假设为YOLOv8，因为YOLOv11尚未发布）的无人机视角下羊群检测系统，并通过PyQt构建UI界面，是一个综合性的项目。以下是详细的步骤和代码示例，包括数据集准备、模型训练、推理以及UI界面构建。

### 一、环境搭建

#### 1. 安装CUDA驱动和Anaconda
参考上一个问题的回答，确保CUDA驱动和Anaconda已正确安装。

#### 2. 创建Python虚拟环境并安装依赖
创建一个新的虚拟环境并安装必要的库：

```bash
conda create -n sheep_detection python=3.9 -y
conda activate sheep_detection
pip install torch torchvision opencv-python PyQt5 ultralytics
```

### 二、数据集准备

#### 1. 数据集结构
数据集组织成如下结构：

```
sheep_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── sheep.yaml
```

#### 2. 数据集配置文件 `sheep.yaml`
创建一个`sheep.yaml`文件来配置数据集：

```yaml
# sheep.yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 1
names: ['sheep']
```

### 三、模型训练

#### 1. 训练脚本 `train.py`
编写一个训练脚本来训练模型：

```python
# train.py
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 开始训练
results = model.train(
    data='sheep_dataset/sheep.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='sheep_yolov8n_640',
    device='cuda',
    workers=8,
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    momentum=0.937,
    patience=50,
    project='runs/sheep',
    amp=True,
    close_mosaic=30,
    cache='disk'
)

print(results)
```

运行训练脚本：

```bash
python train.py
```

### 四、推理代码

#### 1. 推理脚本 `detect.py`
编写一个推理脚本来进行图片、视频和摄像头实时检测：

```python
# detect.py
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/sheep/sheep_yolov8n_640/weights/best.pt')

def detect_image(image_path):
    results = model.predict(source=image_path, conf=0.3, save=True, project='runs/detect', name='image')
    print(f"检测完成，结果保存在 runs/detect/image/")

def detect_video(video_path):
    results = model.predict(source=video_path, conf=0.3, save=True, project='runs/detect', name='video')
    print(f"检测完成，结果保存在 runs/detect/video/")

def detect_camera():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=0.3)
        for r in results:
            annotated_frame = r.plot()
            cv2.imshow('YOLOv8 Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # detect_image('path_to_image.jpg')
    # detect_video('path_to_video.mp4')
    detect_camera()
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a40cdf6ee69146fd9428f35f8fd8afda.png)

### 五、构建PyQt UI界面

#### 1. UI设计与实现
使用PyQt5构建一个简单的UI界面：

```python
# ui.py
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QTextEdit, QComboBox, QLineEdit
from PyQt5.QtGui import QPixmap
import cv2
from detect import detect_image, detect_video, detect_camera

class SheepDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle('基于YOLOv8的无人机视角下羊群检测系统')
        self.setGeometry(100, 100, 800, 600)

        central_widget = QWidget()
        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.load_image_button = QPushButton('加载图片', self)
        self.load_image_button.clicked.connect(self.load_image)
        layout.addWidget(self.load_image_button)

        self.load_video_button = QPushButton('加载视频', self)
        self.load_video_button.clicked.connect(self.load_video)
        layout.addWidget(self.load_video_button)

        self.camera_button = QPushButton('开启摄像头', self)
        self.camera_button.clicked.connect(self.start_camera)
        layout.addWidget(self.camera_button)

        self.save_button = QPushButton('保存结果', self)
        self.save_button.clicked.connect(self.save_results)
        layout.addWidget(self.save_button)

        self.exit_button = QPushButton('退出', self)
        self.exit_button.clicked.connect(self.close)
        layout.addWidget(self.exit_button)

        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片文件", "", "Images (*.png *.xpm *.jpg *.bmp);;All Files (*)", options=options)
        if file_name:
            detect_image(file_name)
            pixmap = QPixmap(file_name)
            self.image_label.setPixmap(pixmap)

    def load_video(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_name:
            detect_video(file_name)

    def start_camera(self):
        detect_camera()

    def save_results(self):
        # 实现保存结果的功能
        pass

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = SheepDetectionApp()
    ex.show()
    sys.exit(app.exec_())
```

### 六、总结

从数据集准备、模型训练、推理到UI界面构建的完整流程。你可以根据实际需求对代码进行调整和优化。实现基于YOLOv8的无人机视角下羊群检测系统。
