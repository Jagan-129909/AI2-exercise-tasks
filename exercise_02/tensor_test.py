import torch

# Creating tensors
a = torch.zeros(3, 4)          # 3x4 tensor of zeros
b = torch.randn(2, 3)          # 2x3 tensor of random values (normal distribution)
c = torch.tensor([1, 2, 3])    # tensor from a Python list

# Inspecting tensors
print(a.shape)    # torch.Size([3, 4])
print(a.dtype)    # torch.float32 (default)
print(a.device)   # cpu (default)

# Moving to GPU
if torch.cuda.is_available():
    a_gpu = a.to('cuda')
    print(a_gpu.device)   # cuda:0  