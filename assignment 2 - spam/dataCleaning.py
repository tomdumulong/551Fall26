# UCI spam dataset
# All that was done here is about inserting the features names to the columns (as headers), so that we could have
# a dataset similar to the one used for assignment 1.
import pandas as pd

features = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
nameless_data = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase.csv"

# [0] selects the first column, to_list() converts into a list
features_names = pd.read_csv(features, header=None)[0].to_list()

# Assign columns names
dataset_with_features_names = pd.read_csv(nameless_data, header = None, names = features_names)

# Export as .csv (which was then uploaded on GitHub for later simplicity)
dataset_with_features_names.to_csv("dataset_551_Assignment2.csv", index = False)



# # scikit-learn version (for "STEP 3 OF 3: NORMALIZATION", see moreDataCleaning.py)
# # 1. Separate target from dataset and establish design matrix + target vector
# X = dataset_551_A2.drop("spam", axis = 1) # Design matrix
# Y = dataset_551_A2["spam"] # Target vector
#
# # 2. Split into train/test sets (assignment requires a "5 train / 95 test" ratio) + mean/std extraction of train set
# X = X.to_numpy() # Convert to numpy object, almost forgot to do it in A1, was about to do the same again here...
# Y = Y.to_numpy() # Idem
#
# # Now, split
# X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size = 0.05, random_state = RANDOM_SEED)
#
# # Extract values from train set only; DO NOT TOUCH THE TEST SET YET!
# train_mean_values = X_train.mean(axis = 0) # Numpy array of shape (57, ) with the mean values of all columns
# train_std_values = X_train.std(axis = 0) # Numpy array of shape (57, ) with the std values of all columns
#
# # 3. Normalization
# X_train = (X_train - train_mean_values) / train_std_values   # Normalize with mean, std values from train set
# print(f"Here is the mean value we're looking to monitor (should be 0): {X_train.mean()}")
# print(f"Here is the std value we're looking to monitor (should be 1): {X_train.std()}")
#
# X_test = (X_test - train_mean_values) / train_std_values   # Normalize with mean, std values from train set
# print(f"Obviously this mean value from test set should not be 0. It turns out to be {X_test.mean()}")
# print(f"Obviously this std value from test set should not be 1. It turns out to be {X_test.std()}")

# We notice some floating point imprecision, which may lead to unstability later. More details in report.