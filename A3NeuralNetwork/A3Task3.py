# Assignment 3
# Task 3, parts 6-7

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device currently used: {device}')

class CNN(nn.Module):

    def __init__(self):
        super().__init__()
        # The FashionMNIST dataset uses a gray scale, so we begin with 1 input channel
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 16, kernel_size = 3, stride = 1, padding = 1)
        self.conv2 = nn.Conv2d(in_channels = 16, out_channels = 16, kernel_size = 3, stride = 1, padding = 1)
        self.fc_hidden = nn.Linear(in_features = 1, out_features = 256)
        self.fc_output = nn.Linear(in_features = 256, out_features = 1)

    def forward(self, X):
        X = self.pool(F.relu(self.conv1(X)))
        X = self.pool(F.relu(self.conv2(X)))
        X = F.relu(self.fc_hidden(X))
        X = self.fc_output(X)
        return X


model = CNN().to(device)