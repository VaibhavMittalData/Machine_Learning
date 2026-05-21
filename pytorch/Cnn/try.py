import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device: ",device)

transform = transforms.ToTensor()

train_data = MNIST(root="data",train=True,download=True,transform = transform)
test_data = MNIST(root="data",train=False,download=True,transform = transform)

test_loader = DataLoader(test_data,shuffle=False,batch_size=64)
train_loader = DataLoader(train_data,shuffle=True,batch_size=64)

class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(28*28,128),nn.ReLU(),nn.Linear(128,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,10))
    def forward(self,x):
        return self.net(x)

Model = MyModule().to(device)

loss_fn = nn.CrossEntropyLoss()
optimzer = optim.Adam(Model.parameters(),lr = 0.01)

for epoch in range(5):
    Model.train()
    total_loss = 0
    for images,labels in train_loader:
        images = images.view(images.size(0),-1).to(device)
        labels = labels.to(device)

        optimzer.zero_grad()
        output = Model(images)
        loss = loss_fn(output,labels)
        loss.backward()
        optimzer.step()
        total_loss+=loss.item()
    print(f"Epoch: {epoch+1}/{5}   Loss: {total_loss/len(train_loader)}")

Model.eval()
correct=0
total = 0

with torch.no_grad():
    for images,labels in test_loader:
        images = images.view(images.size(0),-1).to(device)
        labels = labels.to(device)

        output = Model(images)
        prediction = output.argmax(dim=1)

        correct+= (prediction==labels).sum().item()
        total+= labels.size(0)

print(f"Accuracy: {correct/total}")


index =0

image,label = test_data[index]

plt.imshow(image.squeeze(),cmap="gray")
plt.title(f"Actual label {label}")
plt.axis("Off")
plt.show()

image = image.view(1,-1).to(device)

with torch.no_grad():
    output = Model(image)
    pred = output.argmax(dim=1).item()

print(f"Actual label {label}")
print(f"Model predict {pred}")

