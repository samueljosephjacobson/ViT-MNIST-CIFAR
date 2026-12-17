import torch
import torch.nn as nn

# F.scaled_dot_product_attention also computes the dot product between query and key, applies a mask if provided, and computes the weighted sum of value.
def scaled_dot_product_attention(query, key, value, mask=None):
    scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5) #Computes the dot product between query and key 
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf")) # Applies mask to the scores. note: fully masked row results in NaN values in the softmax output.
    attention_weights = torch.softmax(scores, dim=-1) # Applies softmax to scores to get attention weights
    output = attention_weights @ value # Computes weighted sum of value. Does not update or project the value up.
    return output, attention_weights


torch.manual_seed(0)
Q = torch.rand(2, 5, 8)
K = torch.rand(2, 5, 8)
V = torch.rand(2, 5, 8)

output, weights = scaled_dot_product_attention(Q, K, V)

print(output)
print(weights)
