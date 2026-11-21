import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torchvision import datasets
from torchvision import transforms
SEED = 42
BATCH_SIZE = 128 # can play around w/ value to optimize
# rng = np.random.default_rng(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device currently used: {device}')

### get augmented data with 5 degrees rotation

train_transform_augmented = transforms.Compose([
    transforms.RandomRotation(5),
    transforms.ToTensor()
])

train_dataset_augmented = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=train_transform_augmented
)

test_dataset_augmented = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True
)

X_augmented = np.array([
    train_dataset_augmented[i][0].numpy()
    for i in range(len(train_dataset_augmented))
])
y_augmented = train_dataset_augmented.targets.numpy()

X_test_augmented = test_dataset_augmented.data.numpy()
y_test_augmented = test_dataset_augmented.targets.numpy()

# scale
X_augmented = X_augmented.astype(np.float32)
X_test_augmented = X_test_augmented.astype(np.float32) / 255.0

X_augmented = X_augmented.reshape(-1, 28*28)
X_test_augmented = X_test_augmented.reshape(-1, 28*28)

# shuffle + split training/validation
rng = np.random.default_rng(SEED)
indices_augmented = rng.permutation(len(X_augmented))

# 80/20 train/validation split
train_size_augmented = int(0.8 * len(X_augmented))
train_indices_augmented = indices_augmented[:train_size_augmented]
val_indices_augmented = indices_augmented[train_size_augmented:]

X_train_augmented = X_augmented[train_indices_augmented]
y_train_augmented = y_augmented[train_indices_augmented]
X_val_augmented = X_augmented[val_indices_augmented]
y_val_augmented = y_augmented[val_indices_augmented]

print("Training:", X_train_augmented.shape, y_train_augmented.shape)
print("Validation:", X_val_augmented.shape, y_val_augmented.shape)
print("Testing:", X_test_augmented.shape, y_test_augmented.shape)

# normalize (using train statistics only)
mean_augmented = X_train_augmented.mean(axis=0, keepdims=True)
std_augmented = X_train_augmented.std(axis=0, keepdims=True)

X_train_normalized_augmented = (X_train_augmented - mean_augmented) / std_augmented
X_val_normalized_augmented = (X_val_augmented - mean_augmented) / std_augmented
X_test_normalized_augmented = (X_test_augmented - mean_augmented) / std_augmented

# batch iterator
def batch_iterator_augmented(X, y, batch_size=BATCH_SIZE, shuffle=False):
    if shuffle:
        idx = rng.permutation(len(X))
    else:
        idx = np.arange(len(X))
    for start in range(0, len(X), batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]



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
        for image, label in batch_iterator_augmented(x, y):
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
number_batches = math.ceil(len(X_train_normalized_augmented) / BATCH_SIZE)
for epoch in range(number_epochs):
    # (1) Train
    CNN_model.train() # Set to train mode
    current_loss = 0.0
    epoch_loss = 0.0

    # From Task 1, images were flattened -> use the normalized data, but will need modifications
    # We also had a batch size of 128 set up, which we use here
    for i, (x, y) in enumerate(batch_iterator_augmented(X_train_normalized_augmented, y_train_augmented, BATCH_SIZE, shuffle=True)):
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
    validation_loss, validation_accuracy = evaluate(CNN_model, X_val_normalized_augmented, y_val_augmented)

    print(f"Validation Loss: {validation_loss:.3f}, Validation Accuracy: {validation_accuracy:.3f}",
          f"Epoch {epoch + 1}: Train Loss {epoch_loss / number_batches:.3f}")

# Testing phase
test_loss, test_accuracy = evaluate(CNN_model, X_test_normalized_augmented, y_test_augmented)
print(f"Test Loss: {test_loss:.3f}, Test Accuracy: {test_accuracy:.3f}")
