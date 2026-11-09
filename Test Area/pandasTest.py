import numpy as np
import pandas as pandas

dataset = pandas.read_csv("/Users/tom/Downloads/bike+sharing+dataset+TEST/day.csv")
# # dataset_numpy = np.load("/Users/tom/Downloads/bike+sharing+dataset+TEST/day.csv", allow_pickle=False)
#
# # with open("/Users/tom/Downloads/bike+sharing+dataset+TEST/day.csv", "r") as f:
# #     print(f.read())
#
#
# print(dataset.head())
# # print(dataset)
# # print(dataset.to_string())
# # print(x.to_string())
#
# # numeric_types = [float, int]
# #
# # def verify_non_numeric(dataset_input):
# #     for element in dataset_input:
# #         if element isinstance(numeric_types):
# #             print(element)
# #     return None
# #
# # print(verify_non_numeric(dataset))
#
#
# import pandas as pd
#
# def verify_non_numeric(dataset):
#     for column in dataset.columns:
#         for value in dataset[column]:
#             if not isinstance(value, (int, float)):
#                 print(column, value)
#
# verify_non_numeric(dataset)
#
#
# # variable = "?"
# print(dataset[dataset.isna().any(axis=1)])
# # print(dataset[dataset.eq(variable).any(axis=1)])



Q1 = dataset["windspeed"].quantile(0.25)
Q3 = dataset["windspeed"].quantile(0.75)
IQR = Q3 - Q1


outliers = (dataset["windspeed"] < Q1 - 1.5 * IQR) | (dataset["windspeed"] > Q3 + 1.5 * IQR)
print(dataset[outliers])




# def show_outliers(dataset, column):
#     outliers = (dataset[column] < Q1 - 1.5 * IQR) | (dataset[column] > Q3 + 1.5 * IQR)
#     print(dataset[outliers.any(axis=1)])
#
#
# show_outliers(dataset, bike_data_column_temperature)
# show_outliers(dataset, bike_data_column_humidity)
# show_outliers(dataset, bike_data_column_windspeed)