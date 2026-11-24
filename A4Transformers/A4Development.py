import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import (DistilBertConfig, DistilBertTokenizer, DistilBertForSequenceClassification,
                          modeling_utils, Trainer, TrainingArguments, TrainerState, TrainerCallback)
import time
import random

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
    return {"accuracy": evaluate_acc(labels, predictions)}


# Generate a DistilBERT (for sequence) model with a configuration having the max_length value of 128
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased', num_labels = 4)

# Set selected fine-tuning values (excluding ones for optimizer)
# Also, the TA's recommendations with fp16 and no save strategy are used
args = TrainingArguments(output_dir = "out", per_device_train_batch_size = 16,
                         num_train_epochs = 3, fp16 = True,
                         eval_strategy = "epoch", logging_strategy = "epoch",
                         save_strategy = "no" )

# Configure optimizer to AdamW, and pass in recommended optimizer fine-tuning values
args = args.set_optimizer(name = "adamw_torch", learning_rate = 2e-5,
                          weight_decay = 0.05 )

# Initialize an object from the Trainer class (we need it for training)
trainer = Trainer(model = model, args = args, train_dataset = train_tokenized,
                     eval_dataset = val_tokenized, compute_metrics = validation_acc)

trainer.train()

log_values = trainer.state.log_history

# Use list comprehensions, otherwise there'd be for loops all over
train_loss = [i["loss"] for i in log_values if "loss" in i]
validation_loss = [i["eval_loss"] for i in log_values if "eval_loss" in i]
validation_accuracy = [i["eval_accuracy"] for i in log_values if "eval_accuracy" in i]
