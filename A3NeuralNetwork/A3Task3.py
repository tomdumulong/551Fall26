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


# HERE
# Tom's Task 3, parts 6-7
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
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

def switch_to_tensors(x, y, device):
    """
    Converts flatten data from Task 1 back to tensors. This is done for the CNN model for A3
    :param x: flattened input
    :param y: label
    :param device: Device of choice; can be CPU if wanted, even though this most likely will be GPU
    :return: images and labels as tensors
    """
    # For flatten images, reshape to (original) 28x28 size, using scale from Task 1
    images = torch.tensor(x, dtype = torch.float32).reshape(-1, 1, 28, 28)
    images = images.to(device) # Push to device of choice

    labels = torch.tensor(y, dtype = torch.long) # Labels weren't flatten, so no reshape
    labels = labels.to(device)

    return images, labels

def evaluate(model, x, y):
    model.eval()
    total_loss = 0.0
    correct = 0.0

    with torch.no_grad(): # Remove every gradient computation (fine since we use backward())
        for image, label in batch_iterator(x, y):
            final_images, final_labels = switch_to_tensors(image, label, device) # Convert to tensors
            output = model(final_images) # Compute outputs

            # Compute loss (as tensor), then convert to a float, then multiply by batch size, which
            # is just the number of how many labels we have on a given run
            total_loss += loss_function(output, final_labels).item() * len(final_labels)

            # With predicted class, compare predictions with label, and count how many "True" we have
            # by converting to float (thus all 0 or 1), and then summing, then returning as a Python
            # number via item()
            correct += (output.argmax(dim = 1) == final_labels).float().sum().item()

    return total_loss / len(x), correct / len(x)

# Create a model instance and move it to the device
CNN_model = CNN().to(device)

# We use cross-entropy loss (0-1 loss was an option since the assignment is based on a classification task, but
# the function is not continuous + l2 loss is not convex), and stochastic gradient descent as our GD algorithm
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(CNN_model.parameters(), lr = 0.01, momentum = 0.9) # 0.9 comes from the lecture notes

# Training phase
number_epochs = 10
number_batches = math.ceil(len(X_train_normalized) / BATCH_SIZE)
for epoch in range(number_epochs):
    # (1) Train
    CNN_model.train() # Set to train mode
    current_loss = 0.0
    epoch_loss = 0.0

    # From Task 1, images were flattened -> use the normalized data, but will need modifications
    # We also had a batch size of 128 set up, which we use here
    for i, (x, y) in enumerate(batch_iterator(X_train_normalized, y_train, BATCH_SIZE, shuffle=True)):
        # Have images and labels in proper shape, and then move to device of choice
        images, labels = switch_to_tensors(x, y, device)

        # Reset all gradients for all tensors
        optimizer.zero_grad()

        outputs = CNN_model(images) # Generate outputs
        loss = loss_function(outputs, labels) # Compute loss
        loss.backward() # Compute gradients of tensors currently used
        optimizer.step() # Update parameters (like gradient update rule seen in lectures)
        current_loss += loss.item() # Update loss
        epoch_loss += loss.item() # Update epoch loss (done on per-epoch basis, will be reset at each loop iteration)

        if i % 100 == 99:
            print(f"Epoch {epoch + 1}/{number_epochs}:"
                  f"Batch {i + 1}/{number_batches}:"
                  f"Loss {current_loss / 100:.3f}") # 3 digits should be enough
            current_loss = 0.0 # Reset at every 100 batches

    # (2) Validation
    CNN_model.eval() # Now set the model to evaluation mode
    validation_loss, validation_accuracy = evaluate(CNN_model, X_val_normalized, y_val)

    print(f"Validation Loss: {validation_loss:.3f}, Validation Accuracy: {validation_accuracy:.3f}",
          f"Epoch {epoch + 1}: Train Loss {epoch_loss / number_batches:.3f}")

# Testing phase
test_loss, test_accuracy = evaluate(CNN_model, X_test_normalized, y_test)
print(f"Test Loss: {test_loss:.3f}, Test Accuracy: {test_accuracy:.3f}")
