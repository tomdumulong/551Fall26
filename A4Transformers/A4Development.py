import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import (DistilBertConfig, DistilBertTokenizer, DistilBertForSequenceClassification,
                          modeling_utils, Trainer, TrainingArguments)
import time

from A3NeuralNetwork.A3Task3 import test_dataset

tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased') # Have it on now, check with Kiana later
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")
#text = "We're almost done with the assignments: YAY! That means the end of COMP 551: noooo"
# encoded_input = tokenizer(text, return_tensors = 'pt')
# output = model(**encoded_input)

num_params_model = model.num_parameters()
print(f"DistilBERT base uncased (sequence classification head)")
print(f"Number of model parameters: {num_params_model}")


# Helper function #1
# Evaluate accuracy via the number of correct labels divided by the total number of elements
def evaluate_acc(y, y_hat):
    return float(np.mean(np.array(y) == np.array(y_hat)))

# Helper function #2
# Provides the validation accuracy; needs to be of class dictionary for the compute_metrics
# function from DistilBERT
def validation_acc(evaluation_predictions):
    logits, labels = evaluation_predictions
    predictions = np.argmax(logits, axis=-1)
    return {"Validation accuracy:": evaluate_acc(labels, predictions)}


# DistilBERT hyperparameters (selected values)
epoch_number = [3, 6, 9, 12]
max_length = [64, 128, 256, 512]
batch_size = [4, 8, 12, 16]

# Optimizer hyperparameters (selected values)
lr = [2e-4, 2e-5, 2e-6]
weights_decay = [0.01, 0.05, 0.1]

# Additional data for plots
results = []
gs_start = time.time()   # Curious about how long grid search will take

# 576 grid search possible combinations
for epoch_number_value in epoch_number:
    for max_length_value in max_length:
        for batch_size_value in batch_size:
            for lr_value in lr:
                for weights_decay_value in weights_decay:

                    # Generate a DistilBERT (for sequence) model with a configuration having the max_length value
                    model_gs = DistilBertForSequenceClassification.from_pretrained(
                        'distilbert-base-uncased',
                        max_position_embeddings = max_length_value, num_labels = 4)

                    # Pass in selected hyperparameters values
                    args = TrainingArguments(per_device_train_batch_size = batch_size_value,
                                             num_train_epochs = epoch_number_value, fp16 = True,
                                             eval_strategy = "epoch", save_strategy = "no" )

                    # Configure optimizer to AdamW, and pass in according optimizer hyperparameters
                    args = args.set_optimizer(name = "adamw_torch", learning_rate = lr_value,
                                              weight_decay = weights_decay_value )

                    # Initialize an object from the Trainer class (we need it for training)
                    trainer_gs = Trainer(model = model_gs, args = args, train_dataset = KIANA90train,
                                         eval_dataset = KIANA10eval, compute_metrics = validation_acc)

                    trainer_gs.train()
                    trainer_gs.evaluate()
                    trainer_gs.end()


gs_elapsed_time = time.time() - gs_start
# In each training epoch, keep track: training loss, validation loss, validation accuracy