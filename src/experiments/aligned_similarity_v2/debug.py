import torch

matrix_8x64 = torch.randn(8, 64)
matrix_16x64 = torch.randn(8, 64)

A = torch.tensor([[1, 0, 0],
                  [0, 1, 0],
                  [0, 0, 1]], dtype=torch.float32)

# Matrix B: 3x3
B = torch.tensor([[0, 1, 0],
                  [0, 0, 1],
                  [1, 0, 0]], dtype=torch.float32)