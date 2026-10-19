# UCI spam dataset
# All that was done here is about inserting the features names to the columns (as headers), so that we could have
# a dataset similar to the one used for assignment 1.
import pandas as pd

features_names = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase_names.csv"
nameless_data = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/spambase.csv"

# [0] selects the first column, to_list() converts into a list.
features_names = pd.read_csv(features_names, header=None)[0].to_list()

# Turns out it's possible to assign columns names that easily: "names = features_names" !
dataset_with_features_names = pd.read_csv(nameless_data, header = None, names = features_names)

# Export as .csv, which was then uploaded on GitHub.
dataset_with_features_names.to_csv("dataset_551_Assignment2.csv", index = False)

# Testing if all works out (GitHub to IDE)
url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/dataset_551_Assignment2.csv"
github_test = pd.read_csv(url)


# Just making sure there is no issue between the dataset modifications process above and importing the new data
# from GitHub
print(dataset_with_features_names.head())
print(github_test.head())