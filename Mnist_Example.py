import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# 1. 하이퍼파라미터 설정
EPOCHS = 5 # 결과를 빨리 보기 위해 에폭을 5로 줄였습니다.
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 2. 데이터셋 준비
# 이미지 데이터를 텐서로 변환하고, 픽셀 값을 0-1 사이로 정규화합니다.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # MNIST 데이터셋의 평균과 표준편차
])

# 학습용 데이터셋과 테스트용 데이터셋 다운로드
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 데이터로더 생성: 데이터를 배치 단위로 묶어줌
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 3. 모델 정의 (간단한 CNN 모델)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 4. 모델, 손실 함수, 옵티마이저 정의
model = SimpleCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. 모델 학습 함수
def train(model, train_loader, optimizer, criterion):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 200 == 0:
            print(f"Train Batch: {batch_idx}/{len(train_loader)} Loss: {loss.item():.6f}")

# 6. 모델 평가 함수
def evaluate(model, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f"\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n")

# ======================================================================
# ⭐️ 8. 결과 시각화 함수 (새로 추가된 부분)
# ======================================================================
def visualize_results(model, test_loader, device):
    model.eval() # 모델을 평가 모드로 설정
    
    # 테스트 로더에서 첫 번째 배치를 가져옴
    data, targets = next(iter(test_loader))
    data, targets = data.to(device), targets.to(device)
    
    # 모델 예측
    with torch.no_grad():
        output = model(data)
    
    # 가장 높은 확률을 가진 클래스를 예측값으로 선택
    preds = output.argmax(dim=1)
    
    # 시각화를 위해 텐서를 CPU로 옮기고 NumPy 배열로 변환
    data = data.cpu().numpy()
    targets = targets.cpu().numpy()
    preds = preds.cpu().numpy()

    # 이미지와 예측/정답 레이블을 함께 출력
    plt.figure(figsize=(12, 6))
    for i in range(10): # 10개만 시각화
        plt.subplot(2, 5, i + 1)
        # 이미지 데이터의 채널 축을 마지막으로 변경 (C, H, W) -> (H, W, C)
        # 흑백 이미지이므로 채널 차원(1)을 제거
        plt.imshow(np.squeeze(data[i]), cmap='gray')
        plt.title(f"Pred: {preds[i]}\nTrue: {targets[i]}", 
                  color=("green" if preds[i] == targets[i] else "red"))
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.show()


# 7. 학습 및 평가 실행
for epoch in range(1, EPOCHS + 1):
    print(f"--- Epoch {epoch} ---")
    train(model, train_loader, optimizer, criterion)
    evaluate(model, test_loader, criterion)

# 학습이 끝난 후 결과 시각화 함수 호출
visualize_results(model, test_loader, DEVICE)