import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device: ",device)

transform = transforms.ToTensor()

train_data =MNIST(
    root = "data",
    train = True,
    download = True,
    transform = transform
)

test_data = MNIST(
    root = "data",
    train = False,
    download = True,
    transform = transform
)

train_loader = DataLoader(
    train_data,
    batch_size = 64,
    shuffle = True
)

test_loader = DataLoader(
    test_data,
    batch_size = 64,
    shuffle = False
)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.CNN = nn.Sequential(
            nn.Conv2d(1,8,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8,16,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,4,kernel_size=2,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.Ann = nn.Sequential(
            nn.Linear(4*4*4,12),
            nn.ReLU(),
            nn.Linear(12,10)
        )
    def forward(self,x):
        x= self.CNN(x)
        images = x.view(x.size(0),-1)
        x = self.Ann(images)
        return x

model = SimpleCNN().to(device)

loss_fn = nn.CrossEntropyLoss()
optimzer = optim.Adam(model.parameters(),lr=0.01)

for epoch in range(3):
    model.train()
    total_loss=0
    
    for images,labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimzer.zero_grad()
        output = model(images)
        loss = loss_fn(output,labels)
        loss.backward()
        optimzer.step()

        total_loss+=loss.item()
    print(f"epcoh: {epoch}/{3}   Loss: {total_loss/len(train_loader)}")

model.eval()
correct =0
total = 0
with torch.no_grad():
    for images,labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        output = model(images)
        prediction =output.argmax(dim=1)

        correct+=(prediction==labels).sum().item()
        total+=labels.size(0)

print(f"Accuray: {correct/total}")

index = 0
image,label = test_data[index]

plt.imshow(image.squeeze(),cmap="gray")
plt.title(f"Actual label {label}")
plt.axis("off")
plt.show()

image = image.unsqueeze(0).to(device)
with torch.no_grad():
    output = model(image)
    pred = output.argmax(dim=1).item()
print(f"Predicted label {pred}")









