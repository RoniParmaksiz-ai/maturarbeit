import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, TensorDataset
import torchvision.models as models
from transformers import loss

#train_dataloader = DataLoader(, batch_size=64)
#test_dataloader = DataLoader(test_data, batch_size=64)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

optimizer.step()

class NeuralNetwork(nn.Module):
    def __init__(self):
        requires_grad=True
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )


loss.backward()


