import torch

# # Simple tensor (no gradient tracking)
# i = torch.tensor([1., 2., 3.])
# print(i)

# # w is a leaf tensor with requires_grad=True
# # This tells PyTorch to track all operations on w
# # and compute gradients for it during backpropagation
# w = torch.tensor([1.], requires_grad=True)

# # Forward pass
# # y depends on w, so it will have a grad_fn (not a leaf tensor)
# y = w * 3
# print(y)

# # Ground truth value
# y_true = torch.tensor([4.])

# # Loss calculation
# # Loss is a scalar, which is required to call backward()
# loss = (y_true - y) ** 2

# # Backward pass
# # backward() computes gradients of loss w.r.t. all leaf tensors
# # that have requires_grad=True
# loss.backward()

# # w.grad stores the gradient of loss with respect to w
# # This value is used by optimizers (SGD, Adam, etc.) to update w
# print(w.grad)


# print("Prediction",y.item())# item Converts a single-value tensor (y) into a normal Python number
# print("Loss",loss.item())
# print("W.grad",w.grad.item())


x = torch.tensor(2.0)
w = torch.tensor(3.0,requires_grad=True)
y_true = torch.tensor(10.0)
lr = 0.1
y_pred=  w*x

loss = (y_pred-y_true)**2

loss.backward()

print("before update")
print("W:",w.item())
print("Loss",loss.item())
print("W.grad",w.grad.item())

with torch.no_grad():
    w-=lr*w.grad
w.grad.zero_()

print("After Update")
print("W:",w.item())
