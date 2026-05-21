import torch 
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision.datasets import MNIST
from torchvision import transforms
import torch.nn as nn


device = "cuda" if torch.cuda.is_available() else "cpu"
print("using device: ",device)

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

class simpleRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=2,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )
        self.ann = nn.Linear(128,10)
    def forward(self,x):
        x  = x.squeeze(1)
        out,_ = self.rnn(x)
        out = out[:,-1,:]
        out = self.ann(out)
        return out


model = simpleRNN()

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.01)

for images,labels in test_loader:
    model.train()
    total_loss=0

    optimizer.zero_grad()
    output = ()
    