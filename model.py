import torch
import torch.nn as nn

def scaled_dot_product_attention(query, key, value, mask=None):
    scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5) #Computes the dot product between query and key 
    if mask is not None:
         scores = scores.masked_fill(~mask, float("-inf")) # Applies mask to the scores. note: fully masked row results in NaN values in the softmax output.
    attention_weights = torch.softmax(scores, dim=-1) # Applies softmax to scores to get attention weights
    output = attention_weights @ value # Computes weighted sum of value. Does not update or project the value up.
    return output


class MultiHeadAttention(nn.Module): #Multihead attention module.

    def __init__(self, d_model, num_heads, bias = False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)
        




    


