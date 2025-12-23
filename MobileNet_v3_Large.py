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
    transforms.ToPILImage(),
    transforms.ToTensor(),
])

# 創建Dataset
dataset = MultiLabelDataset(csv_file='/home/master_114/e24091027/03｜EAI_Final/Label_new.csv', root_dir='/home/master_114/e24091027/03｜EAI_Final/X｜Total', transform=transform)
test_dataset = MultiLabelDataset(csv_file='/home/master_114/e24091027/03｜EAI_Final/Label_test.csv', root_dir='/home/master_114/e24091027/03｜EAI_Final/Test', transform=transform)
# 獲取 dataset 的大小
dataset_size = len(dataset)

# # 設置要檢查的樣本索引
# sample_index = 1  # 你想要檢查的樣本索引

# sample_image, sample_label = dataset[sample_index]

# # 檢查圖片和標籤的大小
# print(f"Sample {sample_index + 1} - Image size: {sample_image.size()}")
# print(f"Sample {sample_index + 1} - Label size: {sample_label.size()}")

# Define the split sizes
train_size = int(0.8 * dataset_size)  # 80% for training
val_size = dataset_size - train_size  # Remaining 20% for validation

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Define batch size and other DataLoader parameters
batch_size_train = 16
batch_size_val = 4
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



class MobileNetV3_Large(nn.Module):
    def __init__(self, num_classes=1):
        super(MobileNetV3_Large, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.hs1 = hswish()

        self.bneck1 = nn.Sequential(
            Block(3, 16, 16, 16, nn.ReLU(inplace=True), None, 1),
            Block(3, 16, 64, 24, nn.ReLU(inplace=True), None, 2),
            Block(3, 24, 72, 24, nn.ReLU(inplace=True), None, 1),
            Block(5, 24, 72, 40, nn.ReLU(inplace=True), SeModule(40), 2),
            Block(5, 40, 120, 40, nn.ReLU(inplace=True), SeModule(40), 1),
            Block(5, 40, 120, 40, nn.ReLU(inplace=True), SeModule(40), 1),
            Block(3, 40, 240, 80, hswish(), None, 2),
            Block(3, 80, 200, 80, hswish(), None, 1),
            Block(3, 80, 184, 80, hswish(), None, 1),
            Block(3, 80, 184, 80, hswish(), None, 1),
            Block(3, 80, 480, 112, hswish(), SeModule(112), 1),
            

        )
        self.bneck2_0 = nn.Sequential(
            Block(3, 112, 672, 112, hswish(), SeModule(112), 1),
            Block(5, 112, 672, 160, hswish(), SeModule(160), 1),
            Block(5, 160, 672, 160, hswish(), SeModule(160), 2),
            Block(5, 160, 960, 160, hswish(), SeModule(160), 1),
        )
        self.bneck2_1 = nn.Sequential(
            Block(3, 112, 672, 112, hswish(), SeModule(112), 1),
            Block(5, 112, 672, 160, hswish(), SeModule(160), 1),
            Block(5, 160, 672, 160, hswish(), SeModule(160), 2),
            Block(5, 160, 960, 160, hswish(), SeModule(160), 1),
        )
        self.bneck2_2 = nn.Sequential(
            Block(3, 112, 672, 112, hswish(), SeModule(112), 1),
            Block(5, 112, 672, 160, hswish(), SeModule(160), 1),
            Block(5, 160, 672, 160, hswish(), SeModule(160), 2),
            Block(5, 160, 960, 160, hswish(), SeModule(160), 1),
        )
        self.bneck2_3 = nn.Sequential(
            Block(3, 112, 672, 112, hswish(), SeModule(112), 1),
            Block(5, 112, 672, 160, hswish(), SeModule(160), 1),
            Block(5, 160, 672, 160, hswish(), SeModule(160), 2),
            Block(5, 160, 960, 160, hswish(), SeModule(160), 1),
        )
        self.bneck2_4 = nn.Sequential(
            Block(3, 112, 672, 112, hswish(), SeModule(112), 1),
            Block(5, 112, 672, 160, hswish(), SeModule(160), 1),
            Block(5, 160, 672, 160, hswish(), SeModule(160), 2),
            Block(5, 160, 960, 160, hswish(), SeModule(160), 1),
        )


        self.conv2_0 = nn.Conv2d(160, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_0 = nn.BatchNorm2d(576)
        self.hs2_0 = hswish()
        self.linear3_0 = nn.Linear(576, 1280)
        self.bn3_0 = nn.BatchNorm1d(1280)
        self.hs3_0 = hswish()
        self.linear4_0 = nn.Linear(1280, num_classes)

        self.conv2_1 = nn.Conv2d(160, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_1 = nn.BatchNorm2d(576)
        self.hs2_1 = hswish()
        self.linear3_1 = nn.Linear(576, 1280)
        self.bn3_1 = nn.BatchNorm1d(1280)
        self.hs3_1 = hswish()
        self.linear4_1 = nn.Linear(1280, num_classes)

        self.conv2_2 = nn.Conv2d(160, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_2 = nn.BatchNorm2d(576)
        self.hs2_2 = hswish()
        self.linear3_2 = nn.Linear(576, 1280)
        self.bn3_2 = nn.BatchNorm1d(1280)
        self.hs3_2 = hswish()
        self.linear4_2 = nn.Linear(1280, num_classes)

        self.conv2_3 = nn.Conv2d(160, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_3 = nn.BatchNorm2d(576)
        self.hs2_3 = hswish()
        self.linear3_3 = nn.Linear(576, 1280)
        self.bn3_3 = nn.BatchNorm1d(1280)
        self.hs3_3 = hswish()
        self.linear4_3 = nn.Linear(1280, num_classes)

        self.conv2_4 = nn.Conv2d(160, 576, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_4 = nn.BatchNorm2d(576)
        self.hs2_4 = hswish()
        self.linear3_4 = nn.Linear(576, 1280)
        self.bn3_4 = nn.BatchNorm1d(1280)
        self.hs3_4 = hswish()
        self.linear4_4 = nn.Linear(1280, num_classes)

        self.init_params()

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


def test():
    net = MobileNetV3_Large()
    x = torch.randn(2,3,224,224)
    y = net(x)
    print(y.size())

# =========Model Training===============
    
    # 定義模型
model = MobileNetV3_Large().to(device)
# 定義優化器
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 定義損失函數
criterion = nn.CrossEntropyLoss()

loss = {}
output = {}
# 訓練模型
for epoch in range(5):

  correct = [0,0,0,0,0]
  total = [0,0,0,0,0]
  for i, (images, labels) in enumerate(train_loader):
      # 前向傳播
      predicted = {}
      output = model(images.to(device))
      #transpose label with numpy array
      transposed_labels = torch.tensor(np.transpose(labels.numpy()), dtype=torch.float32).to(device)
      for j in range(5):
        _, predicted[j] = torch.max(output[j].data, 1)
        # print('transposed_labels:',transposed_labels)
        # print('transposed_labels[j].size():',transposed_labels[j].size(0))
        total[j] += transposed_labels[j].size(0)
        # print('predictd')
        # print(predicted[j])
        # print('labels')
        # print(transposed_labels[j])
        correct[j] += (predicted[j] == transposed_labels[j]).sum().item()
      # print("output")
      # print(output)
      # print("labels")
      # print(transposed_labels)
      # 計算損失
      loss = [(criterion(output[j].squeeze(), transposed_labels[j])/batch_size_train) for j in range(5)]

      # 反向傳播
      optimizer.zero_grad()
      for j in range(5):
        loss[j].backward(retain_graph=True)
      optimizer.step()

      #每 10 個 batch 輸出一次進度
      if i % 32 == 0:
        for j in range(5):
          print('Training epoch: {}, branch: {}, loss: {}'.format(epoch, j, loss[j]))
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

  # 評估模型
  correct = [0,0,0,0,0]
  total = [0,0,0,0,0]
  for i, (images, labels) in enumerate(val_loader):
        # 前向傳播
        predicted = {}
        output = model(images.to(device))
        #transpose label with numpy array
        transposed_labels = torch.tensor(np.transpose(labels.numpy()), dtype=torch.float32).to(device)
        for j in range(5):
          _, predicted[j] = torch.max(output[j].data, 1)
          # print('transposed_labels:',transposed_labels)
          # print('transposed_labels[j].size():',transposed_labels[j].size(0))
          total[j] += transposed_labels[j].size(0)
          # print('predictd')
          # print(predicted[j])
          # print('labels')
          # print(transposed_labels[j])
          correct[j] += (predicted[j] == transposed_labels[j]).sum().item()
        # print("output")
        # print(output)
        # print("labels")
        # print(transposed_labels)
        # 計算損失
        loss = [(criterion(output[j].squeeze(), transposed_labels[j])/batch_size_val) for j in range(5)]
        #每 10 個 batch 輸出一次進度
        if i % 32 == 0:
          for j in range(5):
            print('Validate epoch: {}, branch: {}, loss: {}'.format(epoch, j, loss[j]))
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

# =========End of Model Training===============
      
#=========Model Testing===============
correct = [0,0,0,0,0]
total = [0,0,0,0,0]
for i, (images, labels) in enumerate(test_loader):
      # 前向傳播
      predicted = {}
      output = model(images.to(device))
      #transpose label with numpy array
      transposed_labels = torch.tensor(np.transpose(labels.numpy()), dtype=torch.float32).to(device)
      for j in range(5):
        _, predicted[j] = torch.max(output[j].data, 1)
        total[j] += transposed_labels[j].size(0)
        correct[j] += (predicted[j] == transposed_labels[j]).sum().item()
      # 計算損失
      loss = [(criterion(output[j].squeeze(), transposed_labels[j])/batch_size_test) for j in range(5)]
      #每 10 個 batch 輸出一次進度
      if i % 32 == 0:
        for j in range(5):
          print('Test branch: {}, loss: {}'.format(j, loss[j]))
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

for j in range(5):
  print('Test branch: {}, loss: {}'.format(j, loss[j]))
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

# Test
        
# import math
# import numpy as np
# from collections import deque

# num_pic = 10

# def calculate_score(A):
#     score = 0
#     for i in range(1,5):
#       if A[i] :
#         score += 5
#     true_count = sum(A)
#     final_score = score + 3*true_count
#     return final_score

# eye_table = [1.0,1.4859942891369484,2.2081790273476245,3.2813414240305514,4.8760546168179015,7.245789314111254,10.767201541058848,16.0,23.77590862619117,35.330864437562006,52.50146278448883]

# score_que = deque(maxlen=num_pic)
# score_sum = 0
# close_eye = deque(maxlen=num_pic)
# close_num = 0

# for i in range(num_pic):
#   A = [1,0,1,0,1]
#   close_eye.append(A[0])
#   close_num += A[0]
#   temp_score = calculate_score(A)
#   score_que.append(temp_score)
#   score_sum += temp_score
# # print(close_eye)
# # print(close_num)
# # print(score_sum)
# # print(score_que)

# for i in range(num_pic+5):
#   B = [0,1,1,0,1]
#   new_score = calculate_score(B)
#   close_num -= close_eye[0]
#   score_sum -= score_que[0]
#   # print("score_que[0]:",score_que[0])
#   score_sum += new_score
#   close_num += B[0]
#   close_eye.append(B[0])
#   score_que.append(new_score)
  
#   print("close_eye:",close_eye)
#   print("Fautigue Score:",score_sum/20+eye_table[close_num])