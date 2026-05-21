import torch 
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader

device ="cuda" if torch.cuda.is_available() else "cpu"
print("using Device: ",device)

transform = transforms.ToTensor()

train_data = MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_data = MNIST(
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
    shuffle=True,
    batch_size=64
)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1,8,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(16*7*7,64),
            nn.ReLU(),
            nn.Linear(64,10)
        )

    def forward(self,x):
        x = self.features(x)
        x = x.view(x.size(0),-1)
        x = self.classifier(x)
        return x
    
model = SimpleCNN().to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.01)

for epoch in range(3):
    model.train()
    total_loss =0

    for images,label in train_loader:
        images = images.to(device)
        label  = label.to(device)

        optimizer.zero_grad()
        output = model(images)
        loss = loss_fn(output,label)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()
    print(f"Epoch {epoch+1}/{3}   Loss: {total_loss:.4f}")

model.eval()
correct =0
total = 0

with torch.no_grad():
    for images,label in test_loader:
        images = images.to(device)
        label = label.to(device)

        output = model(images)
        prediction = output.argmax(dim=1)

        correct+=(prediction==label).sum().item()
        total+=label.size(0)

accuray = 100*correct/total
print(f"Accuracy: {accuray:.2f}")

        

