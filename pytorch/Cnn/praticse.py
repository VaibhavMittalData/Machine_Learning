import torch 
import torch.nn as nn
import torch.optim as optim

class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,4),
            nn.ReLU(),
            nn.Linear(4,3),
            nn.ReLU(),
            nn.Linear(3,1))
    def forward(self,x):
        return self.net(x)
x = torch.tensor([[1., 2.]])
y = torch.tensor([[6.]])

model = MyModule()
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(),lr=0.1)

for epochs in range(10):
    optimizer.zero_grad()
    y_pred = model(x)
    loss = loss_fn(y_pred,y)
    loss.backward()
    optimizer.step()
    print(loss.item())

