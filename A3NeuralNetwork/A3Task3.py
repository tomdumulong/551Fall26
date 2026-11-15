# Assignment 3
# Task 3, parts 6-7

# KIANA'S TASK 1
import numpy as np
from torchvision import datasets
SEED = 42
BATCH_SIZE = 128 # can play around w/ value to optimize
# rng = np.random.default_rng(42)

# load dataset using default train/test split
train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True)

X = train_dataset.data.numpy()
y = train_dataset.targets.numpy()

X_test = test_dataset.data.numpy()
y_test = test_dataset.targets.numpy()

# scale
X = X.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# flatten
X = X.reshape(-1, 28*28)
X_test = X_test.reshape(-1, 28*28)

# shuffle + split training/validation
rng = np.random.default_rng(SEED)
indices = rng.permutation(len(X))

# 80/20 train/validation split
train_size = int(0.8 * len(X))
train_indices = indices[:train_size]
val_indices = indices[train_size:]

X_train = X[train_indices]
y_train = y[train_indices]
X_val = X[val_indices]
y_val = y[val_indices]

print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

# normalize (using train statistics only)
mean = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)

X_train_normalized = (X_train - mean) / std
X_val_normalized = (X_val - mean) / std
X_test_normalized = (X_test - mean) / std

# batch iterator
def batch_iterator(X, y, batch_size=BATCH_SIZE, shuffle=False):
    if shuffle:
        idx = rng.permutation(len(X))
    else:
        idx = np.arange(len(X))
    for start in range(0, len(X), batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]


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
        self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2)

        # 2 pool operations are applied in the forward function, each halving width + height of 28x28 images,
        # so in_features of the "flatten" vector at the first fully connected (hidden) layer works with 7x7
        # images, with 16 out_channels from the second convolutional layer (i.e., "conv2"), so in_features
        # is 16*7*7 = 784.
        self.fc_hidden = nn.Linear(in_features = 16*7*7, out_features = 256)

        # Dataset has 10 classes -> out_features at 10
        self.fc_output = nn.Linear(in_features = 256, out_features = 10)

    def forward(self, X):
        # (1) Pass input into first convolutional layer, (2) pass result into ReLU activation function, and
        # (3) pool result with a 2x2 strategy (will later bring total number of weights between flatten layer
        # and fully-connected hidden layer from 16*28*28 (roughly 3.2M) to 16*7*7 (about 200k) -> could help
        # with overfitting and training time).
        X = self.conv1(X)
        X = F.relu(X)
        X = self.pool(X)

        # Repeat the same process for second convolutional layer
        X = self.conv2(X)
        X = F.relu(X)
        X = self.pool(X)

        # Flatten (i.e., jump from convolutional layer to fully-connected hidden layer)
        X = X.view(X.size(0), -1)

        # (1) Pass into the hidden fully-connected layer, and (2) pass result into ReLU activation function
        X = self.fc_hidden(X)
        X = F.relu(X)

        # Pass into the fully-connected output layer; result is the output we're looking for
        X = self.fc_output(X)

        return X

# Create a model instance and move it to the device
CNN_model = CNN().to(device)

# We use cross-entropy loss (0-1 loss was an option since the assignment is based on a classification task, but
# the function is not continuous + l2 loss is not convex), and stochastic gradient descent as our GD algorithm
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(CNN_model.parameters(), lr = 0.01, momentum = 0.9) # 0.9 comes from the lecture notes

# Training phase
number_epochs = 10
for epoch in range(number_epochs):
    # (1) Train
    CNN.model.train()
    current_loss = 0.0

    for i, (images, labels) in enumerate(X_train):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = CNN_model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        current_loss += loss.item()

        if i % 100 == 99:
            print(f"Epoch {epoch + 1}/{number_epochs}:"
                  f"Batch {i + 1}/{len(X_train)}:"
                  f"Loss {current_loss / 100:.4f}")

    # (2) Validation



