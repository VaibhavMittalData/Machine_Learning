import torch
print("without seeding")
a = torch.rand(3,3)
print(a)
print("with seeding")
torch.manual_seed(100)
z = torch.rand(2,3)
print(z)


