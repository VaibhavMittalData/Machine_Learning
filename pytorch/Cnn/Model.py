import torch
import torch.nn as nn
import torch.optim as optim


class MyMode(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3,1)
    def forward(self,x):
        return self.layer(x)
    
x = torch.tensor([[1.,2.,3.]])
y =  torch.tensor([6.])
model = MyMode()

loss_fn = nn.MSELoss()

optimiser = optim.Adam(model.parameters(),lr=0.2)
for epoch in range(10):
    optimiser.zero_grad()
    y_pred = model(x)
    loss = loss_fn(y_pred,y)
    loss.backward()
    optimiser.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
torch.save(model.state_dict(),"Linear_model.pth")