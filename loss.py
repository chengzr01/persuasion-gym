import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch.nn as nn

model_name = 'gpt2'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.resize_token_embeddings(len(tokenizer))

texts = [
    "The capital of France is",
    "The capital of Germany is"
]

encoding = tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
input_ids = encoding['input_ids']
attention_mask = encoding['attention_mask']

labels = input_ids.clone()
labels[input_ids == tokenizer.pad_token_id] = -100

outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

decoded_texts = tokenizer.batch_decode(torch.argmax(outputs.logits, dim=-1), skip_special_tokens=True)
print(decoded_texts)

loss = outputs.loss

print(f"MLE (Cross-Entropy) Loss: {loss.item():.4f}")