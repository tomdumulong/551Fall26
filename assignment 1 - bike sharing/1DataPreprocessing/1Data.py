from cProfile import label

import numpy as numpy
import pandas as pandas
import matplotlib.pyplot as plt


# 1.1 - LOADING THE DATA
bike_dataset_551 = pandas.read_csv("../bike+sharing+dataset/day.csv")
# print(bike_dataset_551.head())
# print(bike_dataset_551.columns.names)


# 1.2 - DATA CLEANING AND PREPROCESSING
# Look for "None" or "NaN"
print(pandas.isna(bike_dataset_551).any(axis="index"))

# Look for mainstream placeholders that could have been used
features_names = ["instant", "dteday", "season", "yr", "mnth", "holiday", "weekday", "workingday",
                  "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]


mainstream_placeholders = ["?", "NA", "Na", "na", "n/a", "NULL", "Null", "null", "MISSING", "Missing",
                           "missing", "UNKNOWN", "Unknown", "unknown", "nil", "NOT AVAILABLE",
                           "Not Available", "Not available", "not available"]

for feature in features_names:
    # Go over every instance of every column feature
    for value in bike_dataset_551[feature]:
        if value in mainstream_placeholders:
            # Returns the bike_dataset_551 row in which one of problematic values was found
            print(bike_dataset_551[bike_dataset_551[feature]==value])

# Features dropping (include binary features too?)
bike_dataset_551 = bike_dataset_551.drop(["instant", "casual", "registered"], axis=1)


# # Normalized data coming by default with dataset; will just add standardization here in case.
# # If it does not work, will remove afterward.
# for feature in ["temp", "atemp", "hum", "windspeed"]:
#     bike_dataset_551[feature] = ( (bike_dataset_551[feature] - bike_dataset_551[feature].mean()) /
#                                   bike_dataset_551[feature].std() )

# One-hot vector encoding
# Binary, ordinal, and combinatorially-heavy categorical features were not one-hot encoded.
bike_dataset_551 = pandas.get_dummies(bike_dataset_551, columns=["season", "yr", "mnth", "weekday",
                                                                 "weekday"], dtype = int)
# print(bike_dataset_551.to_string())


# not mine but interesting: print(bike_dataset_551[bike_dataset_551.isna().any(axis="columns")])


# 1.3 - DATA VISUALIZATION AND EXPLORATORY ANALYSIS
# Distribution of target variable
plt.hist(bike_dataset_551["cnt"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Target Variable Distribution")
plt.xlabel("Target Variable (Count of total rental bikes per day)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# Bar chart weathersit feature
weather_categories_count = bike_dataset_551["weathersit"].value_counts().sort_index()
plt.bar(weather_categories_count.index, weather_categories_count.values, color = "deepskyblue",
        edgecolor = "midnightblue")
plt.xticks([1,2,3,4])
plt.xlabel("Weather Categories")
plt.ylabel("Frequency")
plt.title("Weather Categories Chart")
plt.show()


# Histogram of normalized temp (°C)
plt.hist(bike_dataset_551["temp"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Normalized Temperature (°C) Histogram")
plt.xlabel("Normalized Temperature (°C) \n (1.0 = Temperature of 41°C)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Histogram of normalized feeling temp (°C)
plt.hist(bike_dataset_551["atemp"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Normalized Feeling Temperature (°C) Histogram")
plt.xlabel("Normalized Feeling Temperature (°C) \n (1.0 = Feeling temperature of 50°C)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Histogram of normalized humidity (%)
plt.hist(bike_dataset_551["hum"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Normalized Humidity (%) Histogram")
plt.xlabel("Normalized Humidity (%) \n (1.0 = Humidity of 100%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Histogram of windpseed (km/h) THAT ONE IS ODD -> I ONLY GET UP TO 0.507463: OUTLIERS REMOVED ALREADY?
plt.hist(bike_dataset_551["windspeed"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Normalized Windspeed (km/h) Histogram")
plt.xlabel("Normalized Windspeed (km/h) \n (1.0 = 67 km/h)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# Scatter plot for normalized-temperature-to-target relation
plt.scatter(bike_dataset_551["temp"], bike_dataset_551["cnt"],
            color="deepskyblue", edgecolor="midnightblue")
plt.title("Relation: Normalized Temperature (°C) and Target Variable")
plt.xlabel("Normalized Temperature (°C)")
plt.ylabel("Target Variable (Count of total rental bikes per day)")
plt.tight_layout()
plt.show()

# Scatter plot for normalized-feeling-temperature-to-target relation
plt.scatter(bike_dataset_551["atemp"], bike_dataset_551["cnt"],
            color="deepskyblue", edgecolor="midnightblue")
plt.title("Relation: Normalized Feeling Temperature (°C) and Target Variable")
plt.xlabel("Normalized Feeling Temperature (°C)")
plt.ylabel("Target Variable (Count of total rental bikes per day)")
plt.tight_layout()
plt.show()

# Scatter plot for normalized-humidity-to-target relation
plt.scatter(bike_dataset_551["hum"], bike_dataset_551["cnt"],
            color="deepskyblue", edgecolor="midnightblue")
plt.title("Relation: Humidity (%) and Target Variable")
plt.xlabel("Normalized Humidity (%)")
plt.ylabel("Target Variable (Count of total rental bikes per day)")
plt.tight_layout()
plt.show()

# Scatter plot for normalized-windspeed-to-target relation
plt.scatter(bike_dataset_551["windspeed"], bike_dataset_551["cnt"],
            color="deepskyblue", edgecolor="midnightblue")
plt.title("Relation: Normalized Windspeed (km/h) and Target Variable")
plt.xlabel("Normalized Windspeed (km/h)")
plt.ylabel("Target Variable (Count of total rental bikes per day)")
plt.tight_layout()
plt.show()


# 2.1 MODEL IMPLEMENTATION
# Separate target from dataset and establish design matrix + target vector
y = bike_dataset_551["cnt"] # Target vector
X = bike_dataset_551.drop("cnt", axis=1) # Design matrix

class LinearRegression:
    def __init__(self):
        pass

    def add_bias(self, X):
        """
        Parameters
        X: Design matrix

        """
        # Handles case where the design matrix is a 1-d numpy array; returns in shape (N,1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        # If adding bias w_0 is requested, append a column with N values, all set to "1"
        if self.add_bias(X):
            X = numpy.column_stack([X, numpy.ones(X.shape[0])])
        return X

    def fit(self, X, y):
        """

        :param self:
        :param X:
        :param y:
        :return:
        """
        # Required for linear regression
        self.add_bias(X)

        # linalg.solve() was considered, but it's probably not the right tool most of the time
        # (square, full-rank matrices are not always a thing)
        self.W = numpy.linalg.lstsq(X,y)[0]
        return self.W

    def predict(self, X):
        """
        :param self:
        """
        self.add_bias(X)
        y_hat = X @ self.W

        return y_hat


# 2.2 TRAIN/TEST SPLIT
rng = numpy.random.default_rng(seed=551)
permutation = rng.permutation(X.shape[0])

# Shuffle design matrix X and target vector y, via the (same) obtained permutation right above
X = X[permutation]
y = y[permutation]

train_to_test_ratio = 0.8
split_index = int(train_to_test_ratio * X.shape[0])

X_train, y_train = X[:split_index], y[:split_index]
X_test, y_test = X[split_index:], y[split_index:]


# 2.3 EVALUATION METRIC
for n in range(1, X.shape[0]):
    MSE = (1/X.shape[0])*(sum)








