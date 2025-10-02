import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import sys

# --- 0. GPU 확인 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != 'cuda':
    print("'GPU'가 아닙니다")
    sys.exit()
print(f"Using device: {device}")


# --- 1. 모델 및 데이터 로더 설정 ---
# 신경망 모델 정의
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 10)
        # 과적합 방지를 위한 Dropout 레이어 추가 (p=0.5)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout(x)
        x = torch.relu(self.fc4(x))
        x = self.dropout(x)
        x = self.fc5(x)
        return x

# 데이터 전처리
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# MNIST 데이터셋 로드
trainset = datasets.MNIST('data', download=True, train=True, transform=transform)
testset = datasets.MNIST('data', download=True, train=False, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=1000, shuffle=False)

# --- 2. 모델 학습 ---
model = Net().to(device) # 모델을 GPU로 이동
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Epoch 횟수를 15회로 늘립니다.
for epoch in range(15):
    running_loss = 0.0
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device) # 데이터를 GPU로 이동
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(trainloader)}")

print("Finished Training")

# --- 3. 모델 평가 및 예측 ---
model.eval()
all_preds = []
all_labels = []
all_images = [] # 모든 이미지를 저장할 리스트
with torch.no_grad():
    for images, labels in testloader:
        images_batch, labels_batch = images.to(device), labels.to(device) # 데이터를 GPU로 이동
        outputs = model(images_batch)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy()) # 결과를 CPU로 이동 후 numpy로 변환
        all_labels.extend(labels_batch.cpu().numpy()) # 결과를 CPU로 이동 후 numpy로 변환
        all_images.extend(images.cpu().numpy()) # 이미지도 CPU로 이동 후 numpy로 변환하여 저장

images = np.array(all_images) # 리스트를 numpy 배열로 변환

# --- 4. 시각화 ---
fig, axes = plt.subplots(10, 10, figsize=(12, 12))
plt.subplots_adjust(wspace=0.0, hspace=0.0)

for i in range(10):
    for j in range(10):
        # 실제 레이블이 i이고, 예측된 레이블이 j인 이미지의 인덱스를 찾습니다.
        idx_to_find = np.where((np.array(all_labels) == i) & (np.array(all_preds) == j))[0]

        ax = axes[i, j]
        if len(idx_to_find) > 0:
            # 해당 이미지를 플롯합니다.
            img = images[idx_to_find[0]].reshape(28, 28)
            ax.imshow(img, cmap='gray')
        else:
            # 해당 케이스의 이미지가 없으면 빈 칸으로 둡니다.
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center')


        ax.set_xticks([])
        ax.set_yticks([])

        # 행과 열의 제목 설정
        if j == 0:
            ax.set_ylabel(f'True: {i}', fontsize=12)
        if i == 0:
            ax.set_title(f'Pred: {j}', fontsize=12)


plt.tight_layout()
# 결과 이미지 파일 이름을 'Mnist_Figure_Improved.png'로 변경
plt.savefig('Mnist_Figure_Improved.png')
# 출력 메시지 변경
print("Visualization saved as Mnist_Figure_Improved.png")
