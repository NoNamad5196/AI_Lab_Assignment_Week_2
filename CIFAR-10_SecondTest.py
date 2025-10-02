import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# 1. 업그레이드된 신경망 정의 (CIFAR-10_Upgrade.py와 동일한 구조)
class UpgradedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2) # 32x32 -> 16x16
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2) # 16x16 -> 8x8
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.classifier(x)
        return x

# 2. 테스트 데이터셋 로드
transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

batch_size = 100
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                         shuffle=True, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 3. 업그레이드된 모델 로드
net = UpgradedNet()
net.load_state_dict(torch.load('./cifar_net_upgraded.pth'))

# 4. 100개의 테스트 이미지 및 예측 가져오기
dataiter = iter(testloader)
images, labels = next(dataiter)

outputs = net(images)
_, predicted = torch.max(outputs, 1)

# 5. 결과 정렬 및 시각화
results = list(zip(images, labels, predicted))
results.sort(key=lambda x: classes[x[1]])

def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    return np.transpose(npimg, (1, 2, 0))

fig = plt.figure(figsize=(20, 20))

for i in range(100):
    image, label, prediction = results[i]
    ax = fig.add_subplot(10, 10, i + 1, xticks=[], yticks=[])
    ax.imshow(imshow(image))
    
    is_correct = (prediction == label)
    title_color = 'green' if is_correct else 'red'
    
    ax.set_title(f"Pred: {classes[prediction]}\nGT: {classes[label]}", color=title_color, fontsize=10)

plt.tight_layout()
# 결과를 'CIFAR-10_Result_Upgrade.png' 이미지 파일로 저장
plt.savefig('CIFAR-10_Result_Upgrade.png')
print('Result image saved to CIFAR-10_Result_Upgrade.png')