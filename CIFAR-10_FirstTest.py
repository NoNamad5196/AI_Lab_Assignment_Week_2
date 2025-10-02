import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# 1. 신경망 정의 (학습 스크립트와 동일한 구조)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 2. 테스트 데이터셋 로드 (100개 이미지 로드를 위해 batch_size 변경)
transform = transforms.Compose(
    [
     transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

batch_size = 100 # 10x10 그리드를 위해 100개 이미지 로드
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                         shuffle=True, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 3. 학습된 모델 로드
net = Net()
net.load_state_dict(torch.load('./cifar_net.pth'))

# 4. 100개의 테스트 이미지 및 예측 가져오기
dataiter = iter(testloader)
images, labels = next(dataiter)

outputs = net(images)
_, predicted = torch.max(outputs, 1)

# 5. 결과 정렬 및 시각화
# Ground Truth 레이블의 클래스 이름에 따라 결과 정렬
results = list(zip(images, labels, predicted))
results.sort(key=lambda x: classes[x[1]])

# 이미지 표시 함수
def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    return np.transpose(npimg, (1, 2, 0))

# 10x10 그리드 생성
fig = plt.figure(figsize=(20, 20))

for i in range(100):
    image, label, prediction = results[i]
    ax = fig.add_subplot(10, 10, i + 1, xticks=[], yticks=[])
    ax.imshow(imshow(image))
    
    # 예측이 맞으면 녹색, 틀리면 빨간색으로 제목 색상 설정
    is_correct = (prediction == label)
    title_color = 'green' if is_correct else 'red'
    
    ax.set_title(f"Pred: {classes[prediction]}\nGT: {classes[label]}", color=title_color, fontsize=10)

plt.tight_layout()
# 결과를 이미지 파일로 저장
plt.savefig('CIFAR-10_Result_Sorted.png')
print('Result image saved to CIFAR-10_Result_Sorted.png')