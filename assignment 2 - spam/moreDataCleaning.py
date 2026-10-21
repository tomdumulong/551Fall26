import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split # Only thing from scikit-learn used for data preprocessing
RANDOM_SEED = 2026
rng = np.random.default_rng(RANDOM_SEED)


# STEP 1 OF 3: ADD FEATURES NAMES TO DATASET
features = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
nameless_data = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase.csv"

# [0] selects the first column, to_list() converts into a list
features_names = pd.read_csv(features, header = None)[0].to_list()

# Assign columns names
dataset_with_features_names = pd.read_csv(nameless_data, header = None, names = features_names)

# Export as .csv (which was then uploaded on GitHub, and reused below as "dataset_551_A2")
dataset_with_features_names.to_csv("dataset_551_Assignment2.csv", index = False)


# STEP 2 OF 3: DATA PREPROCESSING
# 1. Initialize a first dataset
url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/dataset_551_Assignment2.csv"
dataset_551_A2 = pd.read_csv(url) # First dataset, uncleaned, unsplit. The features names were added

# Just having all the features names in a list so I can easily iterate over them when need be
features_names = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
features_names = pd.read_csv(features_names, header = None)[0].to_list()
features_names.pop() # Remove target feature from the features names; if reference needed, use target vector.

# 2. Look for "None" or "NaN"
print(pd.isna(dataset_551_A2).any(axis = "index"))

# 2. Look if any value is not an integer or a float. All 57 features must have real or integer values,
#    and target is binary. If anything else besides a float, integer, positive float/integer is within
#    the dataset, we report it.
for feature in features_names:
    # Go over every instance of every column feature
    for value in dataset_551_A2[feature]:
        if type(value) not in [float, int] or value < 0:
            # Returns the dataset_551_A2 row in which one of problematic values was found
            print(dataset_551_A2[dataset_551_A2[feature]==value])

# According to authors of dataset, there should not be any missing value, and both isna() call
# and search for non-numerical/negative values above returned no match. So far, so good...

# 3. No one-hot encoding required:
# Design matrix (derived below) -> 57 continuous features
# Target vector (derived below) is binary -> target vector never one-hot encoded

# 4. Leave all possible outliers in place. Yes, this feels counterintuitive -> more explanations in the report.

# CONCLUSION FOR DATA PREPROCESSING:
# dataset_551_A2 is approved for assignment usage. We next need to split with a 5/95 ratio (5% train, 95% test).
# That step was however put directly in the notebook for simplicity.


# STEP 3 OF 3: NORMALIZATION
X = dataset_551_A2.drop("spam", axis = 1) # Design matrix
Y = dataset_551_A2["spam"] # Target vector

X = X.to_numpy()
Y = Y.to_numpy()
permutation_551 = rng.permutation(X.shape[0]) # Use seed provided by TAs.

# Shuffle design matrix X and target vector y, via the (same) obtained permutation right above
X = X[permutation_551]
Y = Y[permutation_551]

train_to_test_ratio = 0.05 # Needs 5% for train set, 95% for test set
split_index = int(train_to_test_ratio * X.shape[0])

# Generate train and test sets
X_train, Y_train = X[:split_index], Y[:split_index]
X_test, Y_test = X[split_index:], Y[split_index:]

# Extract values from train set only; DO NOT TOUCH THE TEST SET YET!
train_mean_values = X_train.mean(axis = 0) # Numpy array of shape (57, ) with the mean values of all columns
train_std_values = X_train.std(axis = 0) # Numpy array of shape (57, ) with the std values of all columns

# Bottom line is that we notice some floating point imprecision, which may lead to unstability later.
# More details in report.

X_train = (X_train - train_mean_values) / train_std_values   # Normalize with mean, std values from train set
X_test = (X_test - train_mean_values) / train_std_values   # Normalize with mean, std values from train set


# Verify normalization worked out.
# print(f"Here is the mean value we're looking to monitor (should be 0): {X_train.mean()}")
# print(f"Here is the std value we're looking to monitor (should be 1): {X_train.std()}")
# print(f"Obviously this mean value from test set should not be 0. It turns out to be {X_test.mean()}")
# print(f"Obviously this std value from test set should not be 1. It turns out to be {X_test.std()}")
# print(f"shape of train {X_train.shape}")
# print(f"shape of test {X_test.shape}")
