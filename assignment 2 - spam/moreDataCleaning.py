import pandas as pandas
import numpy as numpy

url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/dataset_551_Assignment2.csv"
dataset_551_A2 = pandas.read_csv(url)
print(dataset_551_A2.head())

# Look for "None" or "NaN"
print(pandas.isna(dataset_551_A2).any(axis="index"))
# Good news is that according to authors of dataset, there should not (that's the key expression: "should not") be
# any missing value, and the isna() call above actually returns all false. So far, so good...

# No one-hot encoding required:
# Design matrix -> 57 continuous features
# Target vector is binary

