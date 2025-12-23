import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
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
from torchvision.transforms import GaussianBlur
import time


no_cuda = False
use_gpu = not no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if use_gpu else "cpu")
print("Currently using device:", device)

class MultiLabelDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.label_df = pd.read_csv(csv_file)  # 讀取CSV中的文件
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.label_df)

    def __getitem__(self, idx):
        img_name = self.label_df.iloc[idx, 0]
        img_path = os.path.join(self.root_dir,img_name)

        image = read_image(img_path)

        #Get Label
        labels = self.label_df.iloc[idx, 1:6].values.astype('float')
        labels = torch.tensor(labels, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)
        return image, labels

# Define Transform (Data Augumentation)
transform = transforms.Compose([
    transforms.Resize([224,224]), 
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomRotation(degrees=15),
    GaussianBlur(kernel_size=3),
    transforms.ToPILImage(),
    transforms.ToTensor(),
])

# 創建Dataset
dataset = MultiLabelDataset(csv_file='/home/master_114/e24091027/03｜EAI_Final/MobileNet/Label_new.csv', root_dir='/home/master_114/e24091027/03｜EAI_Final/X｜Total', transform=transform)
test_dataset = MultiLabelDataset(csv_file='/home/master_114/e24091027/03｜EAI_Final/MobileNet/Label_test.csv', root_dir='/home/master_114/e24091027/03｜EAI_Final/Test', transform=transform)
# 獲取 dataset 的大小
dataset_size = len(dataset)

# Define the split sizes
train_size = int(0.8 * dataset_size)  # 80% for training
val_size = dataset_size - train_size  # Remaining 20% for validation

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Define batch size and other DataLoader parameters
batch_size_train = 64
batch_size_val = 32
batch_size_test = 4
num_workers = 2

# Create DataLoader for training and validation sets
train_loader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size_test, shuffle=True)

class hswish(nn.Module):
    def forward(self, x):
        out = x * F.relu6(x + 3, inplace=True) / 6
        return out


class hsigmoid(nn.Module):
    def forward(self, x):
        out = F.relu6(x + 3, inplace=True) / 6
        return out


class SeModule(nn.Module):
    def __init__(self, in_size, reduction=4):
        super(SeModule, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_size, in_size // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_size // reduction, in_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size),
            hsigmoid()
        )

    def forward(self, x):
        return x * self.se(x)


class Block(nn.Module):
    '''expand + depthwise + pointwise'''
    def __init__(self, kernel_size, in_size, expand_size, out_size, nolinear, semodule, stride):
        super(Block, self).__init__()
        self.stride = stride
        self.se = semodule

        self.conv1 = nn.Conv2d(in_size, expand_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(expand_size)
        self.nolinear1 = nolinear
        self.conv2 = nn.Conv2d(expand_size, expand_size, kernel_size=kernel_size, stride=stride, padding=kernel_size//2, groups=expand_size, bias=False)
        self.bn2 = nn.BatchNorm2d(expand_size)
        self.nolinear2 = nolinear
        self.conv3 = nn.Conv2d(expand_size, out_size, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_size)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_size != out_size:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_size, out_size, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_size),
            )

    def forward(self, x):
        out = self.nolinear1(self.bn1(self.conv1(x)))
        out = self.nolinear2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se != None:
            out = self.se(out)
        out = out + self.shortcut(x) if self.stride==1 else out
        return out



class MobileNetV3_Small(nn.Module):
  def __init__(self, num_classes=2):
      super(MobileNetV3_Small, self).__init__()
      self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False)
      self.bn1 = nn.BatchNorm2d(16)
      self.hs1 = hswish()

      self.bneck1 = nn.Sequential(
          Block(3, 16, 16, 16, nn.ReLU(inplace=True), SeModule(16), 2),
          Block(3, 16, 72, 24, nn.ReLU(inplace=True), None, 2),
          Block(3, 24, 88, 24, nn.ReLU(inplace=True), None, 1),
          Block(5, 24, 96, 40, hswish(), SeModule(40), 2),
          Block(5, 40, 240, 40, hswish(), SeModule(40), 1),
          Block(5, 40, 240, 40, hswish(), SeModule(40), 1),
          Block(5, 40, 120, 48, hswish(), SeModule(48), 1),
          Block(5, 48, 144, 48, hswish(), SeModule(48), 1),
          Block(5, 48, 288, 96, hswish(), SeModule(96), 2),

      )

      self.bneck2_0 = nn.Sequential(
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1)
      )
      self.bneck2_1 = nn.Sequential(
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1)
      )
      self.bneck2_2 = nn.Sequential(
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1)
      )
      self.bneck2_3 = nn.Sequential(
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1)
      )
      self.bneck2_4 = nn.Sequential(
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1),
          Block(5, 96, 576, 96, hswish(), SeModule(96), 1)
      )

      self.conv2_0 = nn.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
      self.bn2_0 = nn.BatchNorm2d(576)
      self.hs2_0 = hswish()
      self.linear3_0 = nn.Linear(576, 1280)
      self.bn3_0 = nn.BatchNorm1d(1280)
      self.hs3_0 = hswish()
      self.linear4_0 = nn.Linear(1280, num_classes)

      self.conv2_1 = nn.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
      self.bn2_1 = nn.BatchNorm2d(576)
      self.hs2_1 = hswish()
      self.linear3_1 = nn.Linear(576, 1280)
      self.bn3_1 = nn.BatchNorm1d(1280)
      self.hs3_1 = hswish()
      self.linear4_1 = nn.Linear(1280, num_classes)

      self.conv2_2 = nn.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
      self.bn2_2 = nn.BatchNorm2d(576)
      self.hs2_2 = hswish()
      self.linear3_2 = nn.Linear(576, 1280)
      self.bn3_2 = nn.BatchNorm1d(1280)
      self.hs3_2 = hswish()
      self.linear4_2 = nn.Linear(1280, num_classes)

      self.conv2_3 = nn.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
      self.bn2_3 = nn.BatchNorm2d(576)
      self.hs2_3 = hswish()
      self.linear3_3 = nn.Linear(576, 1280)
      self.bn3_3 = nn.BatchNorm1d(1280)
      self.hs3_3 = hswish()
      self.linear4_3 = nn.Linear(1280, num_classes)

      self.conv2_4 = nn.Conv2d(96, 576, kernel_size=1, stride=1, padding=0, bias=False)
      self.bn2_4 = nn.BatchNorm2d(576)
      self.hs2_4 = hswish()
      self.linear3_4 = nn.Linear(576, 1280)
      self.bn3_4 = nn.BatchNorm1d(1280)
      self.hs3_4 = hswish()
      self.linear4_4 = nn.Linear(1280, num_classes)

  def init_params(self):
      for m in self.modules():
          if isinstance(m, nn.Conv2d):
              init.kaiming_normal_(m.weight, mode='fan_out')
              if m.bias is not None:
                  init.constant_(m.bias, 0)
          elif isinstance(m, nn.BatchNorm2d):
              init.constant_(m.weight, 1)
              init.constant_(m.bias, 0)
          elif isinstance(m, nn.Linear):
              init.normal_(m.weight, std=0.001)
              if m.bias is not None:
                  init.constant_(m.bias, 0)

  def forward(self, x):
      tmp_output = self.hs1(self.bn1(self.conv1(x)))
      tmp_output = self.bneck1(tmp_output)
      output = {}
      
      output[0] = self.bneck2_0(tmp_output)
      output[0] = self.hs2_0(self.bn2_0(self.conv2_0(output[0])))
      output[0] = F.avg_pool2d(output[0], 7)
      output[0] = output[0].view(output[0].size(0), -1)
      output[0] = self.hs3_0(self.bn3_0(self.linear3_0(output[0])))
      output[0] = self.linear4_0(output[0])

      output[1] = self.bneck2_1(tmp_output)
      output[1] = self.hs2_1(self.bn2_1(self.conv2_1(output[1])))
      output[1] = F.avg_pool2d(output[1], 7)
      output[1] = output[1].view(output[1].size(0), -1)
      output[1] = self.hs3_1(self.bn3_1(self.linear3_1(output[1])))
      output[1] = self.linear4_1(output[1])
      
      output[2] = self.bneck2_2(tmp_output)
      output[2] = self.hs2_2(self.bn2_2(self.conv2_2(output[2])))
      output[2] = F.avg_pool2d(output[2], 7)
      output[2] = output[2].view(output[2].size(0), -1)
      output[2] = self.hs3_2(self.bn3_2(self.linear3_2(output[2])))
      output[2] = self.linear4_2(output[2])
      
      output[3] = self.bneck2_3(tmp_output)
      output[3] = self.hs2_3(self.bn2_3(self.conv2_3(output[3])))
      output[3] = F.avg_pool2d(output[3], 7)
      output[3] = output[3].view(output[3].size(0), -1)
      output[3] = self.hs3_3(self.bn3_3(self.linear3_3(output[3])))
      output[3] = self.linear4_3(output[3])
      
      output[4] = self.bneck2_4(tmp_output)
      output[4] = self.hs2_4(self.bn2_4(self.conv2_4(output[4])))
      output[4] = F.avg_pool2d(output[4], 7)
      output[4] = output[4].view(output[4].size(0), -1)
      output[4] = self.hs3_4(self.bn3_4(self.linear3_4(output[4])))
      output[4] = self.linear4_4(output[4])
      return output

# =========Model Training===============
    
# =========Model Training===============

    # 定義模型
model = MobileNetV3_Small().to(device)
# 定義優化器
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 定義損失函數
criterion = nn.BCELoss()
num_epochs = 10

loss = {}

# Model Training

for epoch in range(num_epochs):
    # Training
    model.train()
    predicted = {}
    correct = [0,0,0,0,0]
    total = [0,0,0,0,0]
    sigmoid_outputs = {}

    for i, (images, labels) in enumerate(train_loader):
        loss = {}
        loss_total = 0.0
        running_loss = [0.0,0.0,0.0,0.0,0.0]
        optimizer.zero_grad()
        outputs = model(images.to(device))
        for j in range(5):
          sigmoid_outputs[j] = torch.sigmoid(outputs[j])
          predicted = (sigmoid_outputs[j][:, 0] > sigmoid_outputs[j][:, 1])
          total[j] += labels[:, j].size(0)
          correct[j] += (predicted == labels[:, j].to(device)).sum().item()

        modified_labels = torch.zeros(labels.size(0), labels.size(1), 2)
        modified_labels[:, :, 0] = labels == 1
        modified_labels[:, :, 1] = labels == 0
        # Calculate Loss

        for j in range(5):  # For every task
            loss[j] = criterion(sigmoid_outputs[j], modified_labels[:, j].to(device))  # Calculate Loss
            running_loss[j] += loss[j].item()
            loss_total = loss[j]

        loss_total.backward()
        optimizer.step()

        if i % 10 == 9:    # 每 10 个 batch 输出一次训练进度
          for j in range(5):
            print('Training epoch: {}, branch: {}, loss: {}'.format(epoch, j, loss[j].item()))
            if j == 0:
              print('close-eye accuracy',float(correct[j]/total[j]))
            elif j == 1:
              print('rub-eye accuracy',float(correct[j]/total[j]))
            elif j == 2:
              print('tilt-head accuracy',float(correct[j]/total[j]))
            elif j == 3:
              print('yawn accuracy',float(correct[j]/total[j]))
            elif j == 4:
              print('lower-head accuracy',float(correct[j]/total[j]))
          print('-----------------')

    model.eval()
    predicted = {}
    correct = [0,0,0,0,0]
    total = [0,0,0,0,0]
    sigmoid_outputs = {}

    #Validation

    for i, (images, labels) in enumerate(val_loader):
        loss = {}
        running_loss = [0.0,0.0,0.0,0.0,0.0]
        optimizer.zero_grad()
        outputs = model(images.to(device))
        for j in range(5):
          sigmoid_outputs[j] = torch.sigmoid(outputs[j])

        for j in range(5):
          sigmoid_outputs[j] = torch.sigmoid(outputs[j])
          predicted = (sigmoid_outputs[j][:, 0] > sigmoid_outputs[j][:, 1])
          total[j] += labels[:, j].size(0)
          correct[j] += (predicted == labels[:, j].to(device)).sum().item()

        modified_labels = torch.zeros(labels.size(0), labels.size(1), 2)
        modified_labels[:, :, 0] = labels == 1
        modified_labels[:, :, 1] = labels == 0
        # Calculate Loss

        for j in range(5):  # For every task
            loss[j] = criterion(sigmoid_outputs[j], modified_labels[:, j].to(device))  # Calculate Loss
            running_loss[j] += loss[j].item()


        if i % 10 == 9:    # 每 10 个 batch 输出一次训练进度
          for j in range(5):
            print('Training epoch: {}, branch: {}, loss: {}'.format(epoch, j, loss[j].item()))
            if j == 0:
              print('close-eye accuracy',float(correct[j]/total[j]))
            elif j == 1:
              print('rub-eye accuracy',float(correct[j]/total[j]))
            elif j == 2:
              print('tilt-head accuracy',float(correct[j]/total[j]))
            elif j == 3:
              print('yawn accuracy',float(correct[j]/total[j]))
            elif j == 4:
              print('lower-head accuracy',float(correct[j]/total[j]))
          print('-----------------')

torch.save(model.state_dict(), '/home/master_114/e24091027/03｜EAI_Final/MobileNet/MobileNet_v3_Small_weights.pth')