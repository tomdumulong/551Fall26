import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split # Only thing from scikit-learn used for data preprocessing
RANDOM_SEED = 2026
rng = np.random.default_rng(RANDOM_SEED)

# Initialize a first dataset
url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/dataset_551_Assignment2.csv"
dataset_551_A2 = pd.read_csv(url) # First dataset, uncleaned, unsplit. The features names were added

# Just having all the features names in a list so I can easily iterate over them when need be
features_names = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
features_names = pd.read_csv(features_names, header=None)[0].to_list()
features_names.pop() # Remove target feature from the features names; if reference needed, use target vector.


# DATA PREPROCESSING
# 1. Look for "None" or "NaN"
print(pd.isna(dataset_551_A2).any(axis="index"))

# 2. Look for mainstream placeholders that could have been used
mainstream_placeholders = ["?", "NA", "Na", "na", "n/a", "NULL", "Null", "null", "MISSING", "Missing",
                           "missing", "UNKNOWN", "Unknown", "unknown", "nil", "NOT AVAILABLE",
                           "Not Available", "Not available", "not available"]

for feature in features_names:
    # Go over every instance of every column feature
    for value in dataset_551_A2[feature]:
        if value in mainstream_placeholders:
            # Returns the dataset_551_A2 row in which one of problematic values was found
            print(dataset_551_A2[dataset_551_A2[feature]==value])

# Good news is that according to authors of dataset, there should not be any missing value, and both isna() call
# and search for mainstream placeholders above actually returned no match. So far, so good...


# 3. No one-hot encoding required:
# Design matrix (derived below) -> 57 continuous features
# Target vector (derived below) is binary -> target vector never one-hot encoded


# 4. Leave all outliers in place (if any). This feels counterintuitive -> more explanations in the report.

# DATA PREPROCESSING CONCLUSION:
# dataset_551_A2 is approved for assignment usage. We next need to split with a 5/95 ratio (5% train, 95% test).


# 4. Separate target from dataset and establish design matrix + target vector
X = dataset_551_A2.drop("spam", axis = 1) # Design matrix
Y = dataset_551_A2["spam"] # Target vector


# 3. Split into train/test sets (assignment requires a "5 train / 95 test" ratio) + extract mean/std from train set
# I'll take the mean and std out of EACH column of the train set and standardize the entire (initial) dataset with
# those mean/std values, so that no data leakage happens from the test set.
X = X.to_numpy() # Convert to numpy object, almost forgot to do it in A1, was about to do the same again here...
Y = Y.to_numpy() # Idem

# Now, split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size = 0.05, random_state = RANDOM_SEED)

# Extract values from train set only; DO NOT TOUCH THE TEST SET
train_mean_values = X_train.mean(axis = 0) # Numpy array of shape (57, ) with the mean values of all columns
train_std_values = X_train.std(axis = 0) # Numpy array of shape (57, ) with the std values of all columns


# 4. Time to standardize the data (zero mean, unit variance) with extracted mean/std values above:
for i, feature in enumerate(features_names):
    dataset_551_A2[feature] = ( (dataset_551_A2[feature] - train_mean_values[i]) / train_std_values[i])
print(dataset_551_A2.head())
print(dataset_551_A2["capital_run_length_total"].mean(axis=0))
