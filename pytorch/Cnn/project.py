import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FashionMNIST
import matplotlib.pyplot as plt


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device Using: ",device)

transform = transforms.ToTensor()



train_data = FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_data = FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_data,
    shuffle=True,
    batch_size=64
)

test_loader = DataLoader(
    test_data,
    shuffle=False,
    batch_size=64
)


class SimpleCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,8,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),#14
            nn.Conv2d(8,16,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),#7
            nn.Conv2d(16,8,kernel_size=2,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),#4
            nn.Conv2d(8,4,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.ann = nn.Sequential(
            nn.Linear(2*2*4,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,10),
        )
    def forward(self,x):
        x = self.cnn(x)
        x = x.view(x.size(0),-1)
        x = self.ann(x)
        return x

model = SimpleCnn().to(device)

loss_fn = nn.CrossEntropyLoss()
optimzer = optim.Adam(model.parameters(),lr =0.001)





for epoch in range(10):
    total_loss=0
    for image,label in train_loader:
        image = image.to(device)
        label = label.to(device)

        optimzer.zero_grad()
        output = model(image)
        loss = loss_fn(output,label)
        loss.backward()
        optimzer.step()

        total_loss+=loss.item()
    print(f"Epoch: {epoch+1}/{5}  Loss: {total_loss/len(train_loader)}")

model.eval() 
correct = 0
total = 0

with torch.no_grad():
    image = image.to(device)
    label = label.to(device)

    prediction = model(image)
    output = prediction.argmax(dim=1)

    correct+=(output==label).sum().item()
    total = label.size(0)
print(f"Accuracy {correct/total}")

index =1
image ,label = test_data[index]
image = image.unsqueeze(0).to(device)
with torch.no_grad():
    pred = model(image).argmax(dim=1).item()
plt.imshow(image.cpu().squeeze(), cmap="gray")
plt.title(f"Actual: {label}, Predicted: {pred}")
plt.axis("off")
plt.show()






