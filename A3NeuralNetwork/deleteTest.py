import matplotlib.pyplot as plt


# Plot #1 (Task 7): Validation accuracy impact of data augmentation for the CNN model
epochs = range(1, number_epochs + 1) # for x-axis

plt.plot(epochs, validation_accs, label = "Non-augmented")
plt.plot(epochs, validation_accs_augmented, label = "Augmented via 5° rotation")
plt.xlabel("Number of Epochs")
plt.ylabel("Validation accuracy")
plt.title("Validation Accuracy Impact of Data Augmentation on One CNN Model")
plt.legend()
plt.tight_layout()
plt.show()


# Plot #2 (Task 7): Train vs Validation Loss comparison
epochs = range(1, number_epochs + 1) # for x-axis

plt.plot(epochs, train_losses_augmented, label = "Train loss (with data augmentation)")
plt.plot(epochs, val_losses_augmented, label = "Validation loss (with data augmentation)")
plt.plot(epochs, train_losses, label = "Train loss (no data augmentation)")
plt.plot(epochs, val_losses, label = "Validation loss (no data augmentation)")
plt.xlabel("Number of Epochs")
plt.ylabel("Loss")
plt.title("CNN on augmented data: Train Loss Against Validation Loss")
plt.legend()
plt.tight_layout()
plt.show()

# We talked about speed in the report. We measured the training time on the same CNN model
# (one with the standard data, the other with the augmented data) and we report the (roughly) 10.6%
# time decrease (training) when using the augmented data. However, Plot #1 (Task 7) right above
# shows the validation accuracy comparison between the two datasets for the same CNN model.
# We also decided to compare the train loss and validation loss both for the non-augmented and
# augmented data.