import torch 
import torch.nn as nn

image = torch.rand(1,1,28,28)

conv = nn.Conv2d(
    in_channels=1,
    out_channels=8,
    kernel_size=3,
    stride = 2,
    padding=0,
)

output = conv(image)
print("Input image", image.shape)
print("Output image", output.shape)


poll = nn.MaxPool2d(
    kernel_size=3,
)

y = poll(image)
print("Input image", image.shape)
print("Output image", y.shape)