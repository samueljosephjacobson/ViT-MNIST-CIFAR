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
        self.d_model = d_model #dimension of each token vector
        self.d_k = d_model // num_heads #dimension of each head vector
        self.W_q = nn.Linear(d_model, d_model, bias=bias) #query projection matrix (Does for ALL heads at once)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)

    def split_heads(self, X, num_heads):
        return X.reshape(X.shape[0], X.shape[1], num_heads, self.d_k).transpose(1, 2)
        #Reshapes and transposes input tensor X to seperate heads. X has (batch, num_heads, #tokens, d_k))
        #Transpose is done after reshape splits last dimension into num_heads and d_k. 

    def merge_heads(self, X):
        return X.transpose(1, 2).reshape(X.shape[0], X.shape[2], -1)

    def forward(self, X, mask=None):
        q = self.split_heads(self.W_q(X), self.num_heads)
        k = self.split_heads(self.W_k(X), self.num_heads)
        v = self.split_heads(self.W_v(X), self.num_heads)
        Y = scaled_dot_product_attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

        



    


