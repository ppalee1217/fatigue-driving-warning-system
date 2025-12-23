import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models  
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np
import os
from torch.nn import init
from torch.utils.data import random_split
import pandas as pd
from torchvision.io import read_image
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import xml.etree.ElementTree as ET
from PIL import Image
import time

class_to_label = {'awake': 0, 'close_eye': 1, 'yawn': 2, 'rob_eye': 3, 'low_head': 4, 'tile_head': 5}

no_cuda = False
use_gpu = not no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if use_gpu else "cpu")
print("Currently using device:", device)

class CustomDataset(Dataset):
    def __init__(self, images_folder, annotations_folder, transform=None):
        self.images_folder = images_folder
        self.annotations_folder = annotations_folder
        self.transform = transform
        self.annotations = self.parse_annotations()

    def parse_annotations(self):
        annotations = []
        for xml_file in os.listdir(self.annotations_folder):
            if xml_file.endswith('.xml'):
                tree = ET.parse(os.path.join(self.annotations_folder, xml_file))
                root = tree.getroot()

                img_name = root.find('filename').text
                img_path = os.path.join(self.images_folder, img_name)
                image = Image.open(img_path)

                objs = root.findall('object')
                for obj in objs:
                    text_label = obj.find('name').text
                    label = class_to_label.get(text_label, -1)
                    bbox = obj.find('bndbox')
                    xmin = int(bbox.find('xmin').text)
                    ymin = int(bbox.find('ymin').text)
                    xmax = int(bbox.find('xmax').text)
                    ymax = int(bbox.find('ymax').text)

                    annotations.append({
                        'image': image,
                        'label': label,
                        'bbox': (xmin, ymin, xmax, ymax)
                    })

        return annotations

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        image = annotation['image']
        label = annotation['label']
        bbox = annotation['bbox']

        if self.transform:
            image = self.transform(image)

        return image, label, bbox

# 設定轉換器（Transforms），這裡可以根據模型的需求進行調整
transform = transforms.Compose([
    transforms.Resize((320, 320)),  # 轉換成模型需要的大小
    transforms.ToTensor(),
])

# 設定資料夾路徑
images_folder = '/home/master_114/e24091027/03｜EAI_Final/Data'
annotations_folder = '/home/master_114/e24091027/03｜EAI_Final/Label_ObjectDetction'

# 建立自定義資料集
custom_dataset = CustomDataset(images_folder, annotations_folder, transform=transform)

# 設定 DataLoader
trainloader = DataLoader(custom_dataset, batch_size=2, shuffle=True)



#============Model Training============

model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=True)
# 定義損失函數和優化器
criterion = nn.CrossEntropyLoss()  # 使用交叉熵損失函數（根據你的任務選擇適當的損失函數）
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 使用Adam優化器，可以調整學習率

# 訓練模型
num_epochs = 10  # 設定訓練迭代次數

for epoch in range(num_epochs):
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        inputs, labels, boundind_boxes = data  # 從資料加載器中取得資料
        boundind_boxes = torch.stack(boundind_boxes)
        inputs, labels,boundind_boxes = inputs.to(device), labels.to(device),boundind_boxes.to(device)  # 將資料移到 GPU 上（如果有的話）
        # 將參數梯度歸零
        optimizer.zero_grad()

        # 正向傳播 + 反向傳播 + 優化
        print(inputs.size())
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 計算統計資訊
        running_loss += loss.item()
        #if i % 100 == 99:  # 每 100 個小批次輸出一次訓練狀況
        print(f'Epoch {epoch + 1}, Batch {i + 1}, Loss: {running_loss / 100}')
        running_loss = 0.0

print('Finished Training')