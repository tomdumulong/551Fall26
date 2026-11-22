import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertConfig, DistilBertTokenizer, DistilBertForSequenceClassification, modeling_utils
import time


# tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")
#text = "We're almost done with the assignments: YAY! That means the end of COMP 551: noooo"
# encoded_input = tokenizer(text, return_tensors = 'pt')
# output = model(**encoded_input)

num_params_model = model.num_parameters()
print(f"DistilBERT base uncased (sequence classification head)")
print(f"Number of model parameters: {num_params_model}")



