import pandas as pandas
import numpy as numpy
import matplotlib.pyplot as plt

dataset = pandas.read_csv("../bike+sharing+dataset/day.csv")


dataset = dataset.drop(["instant","casual", "registered"], axis=1)
dataset = pandas.get_dummies(dataset, columns=["yr"], dtype = int)
print(dataset.to_string())

# # print("TOM")
# for test in ["temp", "atemp", "hum", "windspeed"]:
#     for value in dataset[test]:
#         if value < 0:
#             print(True)
#         if value > 1:
#             print(True)
#
#
# # Continuous data categories come normalized by default. However, we notice mean and standard deviation
# for element in ["temp", "atemp", "hum", "windspeed"]:
#     x=dataset[element].std()
#     print(f"std dev of {element}: {x}")
#
#     y=dataset[element].mean()
#     print(f"mean of {element}: {y}")
#
#
# # plt.plot(dataset["dteday"], dataset["atemp"])
# # plt.xlabel("temp"); plt.ylabel("dteday")
# # plt.show()
#


# plt.plot(dataset['mnth'], dataset[""])
# plt.xlabel("FUCK")
# plt.rcParams['font.sans-serif'] = ['Times New Roman']
# plt.show()

# plt.hist(dataset["cnt"], bins=25, color="deepskyblue", edgecolor="midnightblue")
# plt.title("Target Variable Distribution")
# plt.xlabel("Target Variable (Count of total rental bikes per day)")
# plt.ylabel("Frequency")
# plt.show()
#
counts = dataset['weathersit'].value_counts()
print(counts)
#
# plt.bar(counts.index, counts.values, edgecolor='black')
# plt.xticks([1, 2, 3, 4])
# plt.xlabel('Weather category')
# plt.ylabel('Frequency')
# plt.title('Frequency of Weather Categories')
# plt.show()

plt.hist(dataset["temp"], bins=25, color="deepskyblue", edgecolor="midnightblue")
plt.title("Normalized Temperature (°C) Histogram")
plt.xlabel("Normalized Temperature (°C) \n (1.0 is 41°C)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


plt.boxplot(dataset["season"], dataset["cnt"])
plt.xlabel("Season ")
plt.ylabel("Cnt of users (daily)")
plt.show()




# Group cnt values by weekday
# grouped_data = [dataset[dataset["weekday"] == day]["cnt"].DataFrame.to_numpy() for day in sorted(dataset["weekday"].unique())]

# plt.boxplot(grouped_data, tick_labels=[0,1,2,3,4,5,6])
# plt.title("Relation: Weekday and Target Variable")
# plt.xlabel("Weekday")
# plt.ylabel("Target Variable (Count of total rental bikes per day)")
# plt.tight_layout()
# plt.show()

# Create a figure and axis
fig, ax = plt.subplots()

# Create a boxplot for the desired column
ax.boxplot(dataset['weekday'])

# Show the plot
plt.show()


# print(dataset['season'].values)


print("HELLO TOM")
print(dataset["cnt"].describe())