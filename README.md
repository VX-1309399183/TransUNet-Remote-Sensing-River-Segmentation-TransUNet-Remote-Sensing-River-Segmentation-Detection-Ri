# TransUNet遥感河流分割项目 pytorch
TransUNet遥感河流分割 TransUNet遥感河流分割检测 河道分割数据集
@[toc]
以下文字及代码仅供参考。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d3fc47be3774222a5e4dd338675559d.png)

项目使用数据集，有训练样本共82个，测试样本8个，原图是三通道彩色图像，label是二值化(0与255)掩模图像

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4eba9d1f4f104bdb99f89f23d8a300bc.png)
### 终端输出总结

#### Epoch 信息
- **Epoch**: 50/50
- **训练进度**: 100% (21/21)
- **验证进度**: 100% (2/2)
- **测试进度**: 100% (2/2)

#### 性能指标
- **损失 (Loss)**: 0.3896240144968033
- **交并比 (IoU)**: 0.9235186874866486
- **F1 分数**: 0.9602185487747192
- **准确率 (Accuracy)**: 0.9908123314380646
- **召回率 (Recall)**: 0.9611675441265106
- **精确率 (Precision)**: 0.9592731297016144

### 代码示例

以下是一个使用PyTorch进行模型训练和评估的示例代码：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import RiverDataset
from model import TransUNet
from metrics import dice_loss, iou_score, f1_score, accuracy, recall, precision

# 超参数
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 数据集和数据加载器
train_dataset = RiverDataset(root_dir='data/train', transform=transforms.ToTensor())
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

val_dataset = RiverDataset(root_dir='data/test', transform=transforms.ToTensor())
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE)

# 模型
model = TransUNet().to(device)

# 损失函数和优化器
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 训练循环
for epoch in range(NUM_EPOCHS):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    # 验证
    model.eval()
    with torch.no_grad():
        total_loss = 0
        total_iou = 0
        total_f1 = 0
        total_accuracy = 0
        total_recall = 0
        total_precision = 0
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predicted = torch.sigmoid(outputs) > 0.5
            total_iou += iou_score(predicted, labels)
            total_f1 += f1_score(predicted, labels)
            total_accuracy += accuracy(predicted, labels)
            total_recall += recall(predicted, labels)
            total_precision += precision(predicted, labels)

        avg_loss = total_loss / len(val_loader)
        avg_iou = total_iou / len(val_loader)
        avg_f1 = total_f1 / len(val_loader)
        avg_accuracy = total_accuracy / len(val_loader)
        avg_recall = total_recall / len(val_loader)
        avg_precision = total_precision / len(val_loader)
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}]')
        print(f'Validation Loss: {avg_loss:.4f}, IoU: {avg_iou:.4f}, F1: {avg_f1:.4f}, Accuracy: {avg_accuracy:.4f}, Recall: {avg_recall:.4f}, Precision: {avg_precision:.4f}')

# 保存模型
torch.save(model.state_dict(), 'river_segmentation.pth')
```

### GUI 界面示例

以下是一个使用 `tkinter` 创建的简单GUI界面，用于加载图像并进行分割：

```python
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import torch

def load_image():
    filename = filedialog.askopenfilename()
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

def segment_image():
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    img = img.to(device)

    model.eval()
    with torch.no_grad():
        output = model(img)
        output = torch.sigmoid(output) > 0.5
        output = output.squeeze().cpu().numpy()

    segmented_img = np.zeros_like(img[0])
    segmented_img[output] = [0, 0, 255]
    segmented_img = np.transpose(segmented_img, (1, 2, 0))
    segmented_img = Image.fromarray(segmented_img.astype(np.uint8))
    segmented_img_tk = ImageTk.PhotoImage(segmented_img)
    segmented_image_label.config(image=segmented_img_tk)
    segmented_image_label.image = segmented_img_tk

root = tk.Tk()
root.title("遥感河流分割")

image_label = tk.Label(root)
image_label.pack(pady=10)

load_button = tk.Button(root, text="加载图像", command=load_image)
load_button.pack(pady=10)

segment_button = tk.Button(root, text="分割图像", command=segment_image)
segment_button.pack(pady=10)

segmented_image_label = tk.Label(root)
segmented_image_label.pack(pady=10)

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TransUNet().to(device)
model.load_state_dict(torch.load('river_segmentation.pth'))
model.eval()

root.mainloop()
```

基于 TransUNet 的遥感河流分割项目，我们可以分为以下几个部分：

1. **数据准备**：准备训练和测试数据集。
2. **模型构建**：构建 TransUNet 模型。
3. **训练代码**：编写训练代码。
4. **GUI 界面**：创建一个 GUI 界面用于加载模型并进行图像分割。

### 1. 数据准备

同学，假设
假设你已经有了训练和测试数据集，并且已经将它们组织成以下结构：

```
data/
├── train/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 2. 模型构建

TransUNet 是一种基于 Transformer 的 U-Net 架构。使用 PyTorch 实现这个模型。以下是一个简单的 TransUNet 模型实现：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b94824da5aab4742828b8f77ee33914f.png)


```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(TransUNet, self).__init__()
        # Define your model architecture here
        # Example: Convolutional layers, Transformer blocks, etc.
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.trans_block = nn.TransformerEncoderLayer(d_model=128, nhead=8)
        self.conv3 = nn.Conv2d(128, out_channels, kernel_size=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.trans_block(x.permute(0, 2, 3, 1).contiguous())
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.conv3(x)
        return x

model = TransUNet()
```

### 3. 训练代码 (`run.py`)

```python
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import RiverDataset
from model import TransUNet
from metrics import dice_loss, iou_score

# Hyperparameters
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset and dataloader
train_dataset = RiverDataset(root_dir='data/train', transform=transforms.ToTensor())
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

val_dataset = RiverDataset(root_dir='data/test', transform=transforms.ToTensor())
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE)

# Model
model = TransUNet().to(device)

# Loss and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training loop
for epoch in range(NUM_EPOCHS):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    # Validation
    model.eval()
    with torch.no_grad():
        total_loss = 0
        total_iou = 0
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predicted = torch.sigmoid(outputs) > 0.5
            total_iou += iou_score(predicted, labels)

        avg_loss = total_loss / len(val_loader)
        avg_iou = total_iou / len(val_loader)
        print(f'Validation Loss: {avg_loss:.4f}, IoU: {avg_iou:.4f}')

# Save the model
torch.save(model.state_dict(), 'river_segmentation.pth')
```

### 4. GUI 界面 (`gui.py`)

```python
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
from model import TransUNet
import torch

def load_image():
    filename = filedialog.askopenfilename()
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

def segment_image():
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    img = img.to(device)

    model.eval()
    with torch.no_grad():
        output = model(img)
        output = torch.sigmoid(output) > 0.5
        output = output.squeeze().cpu().numpy()

    segmented_img = np.zeros_like(img[0])
    segmented_img[output] = [0, 0, 255]
    segmented_img = np.transpose(segmented_img, (1, 2, 0))
    segmented_img = Image.fromarray(segmented_img.astype(np.uint8))
    segmented_img_tk = ImageTk.PhotoImage(segmented_img)
    segmented_image_label.config(image=segmented_img_tk)
    segmented_image_label.image = segmented_img_tk

root = tk.Tk()
root.title("Remote Sensing River Segmentation")

image_label = tk.Label(root)
image_label.pack(pady=10)

load_button = tk.Button(root, text="Load Image", command=load_image)
load_button.pack(pady=10)

segment_button = tk.Button(root, text="Segment Image", command=segment_image)
segment_button.pack(pady=10)

segmented_image_label = tk.Label(root)
segmented_image_label.pack(pady=10)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TransUNet().to(device)
model.load_state_dict(torch.load('river_segmentation.pth'))
model.eval()

root.mainloop()
```

### 5. 运行环境配置

确保你的环境中安装了以下依赖项：

```bash
pip install -r requirements.txt
```

### 6. 数据集类 (`dataset.py`)

```python
import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class RiverDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []

        for filename in os.listdir(os.path.join(root_dir, 'images')):
            self.images.append(os.path.join(root_dir, 'images', filename))
            self.labels.append(os.path.join(root_dir, 'labels', filename))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        label = Image.open(self.labels[idx]).convert('L')

        if self.transform:
            image = self.transform(image)
            label = self.transform(label)

        return image, label
```

### 7. 度量函数 (`metrics.py`)

```python
import torch
import torch.nn.functional as F

def dice_loss(input, target):
    smooth = 1.
    iflat = input.view(-1)
    tflat = target.view(-1)
    intersection = (iflat * tflat).sum()

    return 1 - ((2. * intersection + smooth) /
                (iflat.sum() + tflat.sum() + smooth))

def iou_score(input, target):
    smooth = 1.

    iflat = input.view(-1)
    tflat = target.view(-1)
    intersection = (iflat * tflat).sum()

    return (intersection + smooth) / (iflat.sum() + tflat.sum() - intersection + smooth)
```

基于PyTorch框架的TransUNet遥感河流分割项目。项目包括训练模型和一个简单的GUI界面用于加载模型并进行语义分割。
1. **环境准备**：
   - Python 3.8
   - PyTorch 1.10.0（支持CPU或GPU）
   - 其他依赖库在`requirements.txt`中列出

2. **数据集描述**：
   - 训练样本：82个三通道彩色图像及其对应的二值化标签图像
   - 测试样本：8个三通道彩色图像及其对应的二值化标签图像

3. **主要文件**：
   - `run.py`：用于开始训练模型
   - GUI程序：用来加载训练好的模型，并选择图片进行语义分割

### 目录结构
```
TransUNet-River-Segmentation/
│
├── data/
│   ├── train_images/
│   │   └── (82 images)
│   ├── train_masks/
│   │   └── (82 masks)
│   ├── test_images/
│   │   └── (8 images)
│   └── test_masks/
│       └── (8 masks)
│
├── models/
│   └── TransUNet.py
│
├── utils/
│   ├── dataset.py
│   └── helpers.py
│
├── gui/
│   └── app.py
│
├── run.py
├── requirements.txt
└── README.md
```

### 核心代码文件

#### `run.py`
```python
import torch
from models.TransUNet import TransUNet
from utils.dataset import RiverDataset
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 数据集与数据加载器
train_dataset = RiverDataset(image_dir='data/train_images', mask_dir='data/train_masks')
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# 初始化模型、损失函数和优化器
model = TransUNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
num_epochs = 20
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, masks)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}')

print("Training complete.")
torch.save(model.state_dict(), 'transunet_river_segmentation.pth')
```

#### `models/TransUNet.py`
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransUNet(nn.Module):
    def __init__(self):
        super(TransUNet, self).__init__()
        # 这里简要定义TransUNet的结构
        # 实际中需要根据论文或者具体需求来定义网络层
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = self.decoder(x)
        return x
```

#### `utils/dataset.py`
```python
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RiverDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index].replace('.jpg', '.png'))
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask
```

#### `gui/app.py`
```python
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
from models.TransUNet import TransUNet
from torchvision import transforms

class App:
    def __init__(self, master):
        self.master = master
        master.title("River Segmentation GUI")

        self.model = TransUNet()
        self.model.load_state_dict(torch.load('transunet_river_segmentation.pth'))
        self.model.eval()

        self.label = tk.Label(master, text="Select an image to segment rivers:")
        self.label.pack()

        self.select_button = tk.Button(master, text="Select Image", command=self.select_image)
        self.select_button.pack()

        self.canvas = tk.Canvas(master, width=512, height=512)
        self.canvas.pack()

    def select_image(self):
        filepath = filedialog.askopenfilename()
        if filepath:
            image = Image.open(filepath).convert("RGB")
            image_tk = ImageTk.PhotoImage(image)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=image_tk)
            self.canvas.image = image_tk

            # Preprocess and predict
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
            input_tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                output = self.model(input_tensor)
            output_image = transforms.ToPILImage()(output.squeeze().cpu())
            output_image_tk = ImageTk.PhotoImage(output_image)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=output_image_tk)
            self.canvas.image = output_image_tk

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
```


