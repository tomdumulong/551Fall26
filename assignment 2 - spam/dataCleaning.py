# Data preprocessing for the UCI spam dataset
# All that was done here is about inserting the features names to the columns (as headers), so that I could have
# a dataset similar to the one for assignment 1. Turns out a lot can be done with pandas.read_csv() and pandas.to_csv()!
import pandas as pd

features_names = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
nameless_data = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase.csv"

# [0] selects the first column, to_list() converts into a list.
features_names = pd.read_csv(features_names, header=None)[0].to_list()

# Turns out it's possible to assign columns names that easily: "names = features_names" !
dataset_with_features_names = pd.read_csv(nameless_data, header = None, names = features_names)

# Export as .csv, which I then uploaded on GitHub.
dataset_with_features_names.to_csv("dataset_551_Assignment2.csv", index = False)

# Testing if all works out
url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/dataset_551_Assignment2.csv"
tester = pd.read_csv(url)


# Some print statements, ignore.
print(dataset_with_features_names.head())
print(tester.head())
print(features_names)
