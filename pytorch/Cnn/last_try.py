import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from sklearn.metrics import accuracy_score

transform = transforms.Compose([
    transforms.Resize([128,128]),
    transforms.ToTensor(),
    transforms.Normalize(
        mean = [0.5,0.5,0.5],
        std = [0.5,0.5,0.5]
    )
])

train_data = datasets.ImageFolder("pytorch/data/train",transform=transform)
test_data = datasets.ImageFolder("pytorch/data/test",transform=transform)

train_loader  = DataLoader(train_data,batch_size=32,shuffle=True)
test_loader  = DataLoader(test_data,batch_size=32,shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("using device",device)

image,label  = train_data[0]
print(image.shape)

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.CNN = nn.Sequential(
            nn.Conv2d(3,8,kernel_size=3,padding=1,stride=1),#128
            nn.ReLU(),
            nn.MaxPool2d(2),#64
            nn.Conv2d(8,16,kernel_size=3,padding=1,stride=1),
            nn.ReLU(),
            nn.MaxPool2d(2),#32
            nn.Conv2d(16,32,kernel_size=3,padding=1,stride=1),#32
            nn.ReLU(),
            nn.MaxPool2d(2),#16
            nn.Conv2d(32,64,kernel_size=3,padding=1,stride=1),#16
            nn.ReLU(),
            nn.MaxPool2d(2),#8
            nn.Conv2d(64,128,kernel_size=3,padding=1,stride=1),#8
            nn.ReLU(),
            nn.MaxPool2d(2)#4
        )

        self.ANN = nn.Sequential(
            nn.Linear(128*4*4,32),
            nn.ReLU(),
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,8),
            nn.ReLU(),
            nn.Linear(8,4),
            nn.ReLU(),
            nn.Linear(4,2),
        )
    
    def forward(self,x):
        x = self.CNN(x)
        x = x.view(x.size(0),-1).to(device)
        x = self.ANN(x)
        return x

Model = MyModel().to(device)

loss_fn = nn.CrossEntropyLoss()
optimzer = optim.Adam(Model.parameters(),lr = 0.001)

epochs = 50

for epoch in range(epochs):
    Model.train()
    total_loss = 0

    for images,labels in train_loader:
        image = images.to(device)
        label = labels.to(device)
        
        optimzer.zero_grad()
        output = Model(image)
        loss = loss_fn(output,label)
        loss.backward()
        optimzer.step()
        total_loss+=loss.item()
    print(f"Epoch: {epoch+1}/{epochs}  loss: {total_loss/len(train_loader)}")

Model.eval()
y_true = []
y_pred = []
with torch.no_grad():
    correct =0
    for images,labels in test_loader:
        image = images.to(device)
        label = labels.to(device)

        output = Model(image)
        result = output.argmax(dim=1)

        y_true.extend(label.cpu().numpy())
        y_pred.extend(result.cpu().numpy())

print(accuracy_score(y_pred,y_true))




