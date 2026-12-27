import torch
import torch.nn as nn


def scaled_dot_product_attention(query, key, value, mask=None):
    scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5) #Computes the dot product between query and key 
    if mask is not None:
         scores = scores.masked_fill(~mask, float("-inf")) # Applies mask to the scores. note: fully masked row results in NaN values in the softmax output.
    attention_weights = torch.softmax(scores, dim=-1) # Applies softmax to scores to get attention weights
    output = attention_weights @ value # Computes weighted sum of value. Does not update or project the value up.
    return output, attention_weights # Attention_weights has shape (..., seq_len_q, seq_len_k) and output has shape (..., seq_len_q, d_v))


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
        #Reshapes and transposes input tensor X to seperate heads. X has (batch, #tokens, dim_model) -> (batch, num_heads, #tokens, d_k))
        #Transpose is done after reshape splits last dimension into num_heads and d_k. 

    def merge_heads(self, X):
        return X.transpose(1, 2).reshape(X.shape[0], X.shape[2], -1)
        #Merges the heads back together so calculations can be done in parallel.
    def forward(self, X, mask=None):
        q = self.split_heads(self.W_q(X), self.num_heads) #Caclulates query, key, and value vectors by applying matricies W_q, W_k, and W_v to input tensor X. Then splits the heads.
        k = self.split_heads(self.W_k(X), self.num_heads)
        v = self.split_heads(self.W_v(X), self.num_heads)
        Y, attention_weights = scaled_dot_product_attention(q, k, v, mask) #Caculates the attention output Y by applying scaled dot product
        return self.W_o(self.merge_heads(Y)), attention_weights # Merges the heads back together and applies the output projection matrix.

class TransformerBlock(nn.Module): #Transformer block. Contains MultiHeadAttention and Feed Forward Layers.        

    def __init__(self, d_model, num_heads, *, dropout=0):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads) #mutlihead attention layer
        self.norm1 = nn.LayerNorm(d_model) #Layer normalization before attention layer
        self.norm2 = nn.LayerNorm(d_model) #Layer normalization before feed forward layer
        self.ffl = nn.Sequential( #Feed forward layer.
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.dropout = nn.Dropout(dropout) #Optional dropout layer.

    def forward(self, X, mask=None):
        Y = self.norm1(X) # Applies Layer normalization before attention layer.
        Y, attention_weights = self.attention(Y, mask)
        X = X + self.dropout(Y) #Applies multihead attention and adds the residual. Dropout is applied to the attention output
        Y = self.norm2(X) # Applies layer normalization before ffl
        X = X + self.dropout(self.ffl(Y)) #applies ffl and adds the residual. Dropout is applied to the ffl output
        return X, attention_weights
    
class PatchEmbedding(nn.Module): #Patch embedding layer. converts images into a sequence of tokens for each patch.
    
    def __init__(self, d_model, img_size, patch_size, num_channels = 3):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.num_patches = (img_size // patch_size) ** 2 #Calculates the number of patches or tokens - 1.
        self.conv = nn.Conv2d(num_channels, d_model, kernel_size=patch_size, stride=patch_size) #Convolutional layer to extract patches from the layer. Each patch is flattened and each color channel is projected into d_model dimensions.

    def forward(self, X):
        X = self.conv(X).flatten(2).transpose(1, 2) #Applies connvolution to extract patches.
        # (batch, c, h, w) -> (batch, d_model, num_patches) -> (batch, num_patches, d_model)
        return X

class VisionTransformer(nn.Module): #Vision transformer model.

    def __init__(self, *, img_size, patch_size, d_model, num_heads, num_blocks, 
                 blk_dropout=0, emb_dropout=0, num_classes=10, num_channels=3):
        super().__init__()
        self.patch_embedding = PatchEmbedding(d_model, img_size, patch_size, num_channels) #Patch embedding layer
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) #Learnable class token
        num_tokens = self.patch_embedding.num_patches + 1 #Number of tokens is number of patches + 1 for the CLS token
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02) #Learnable positional embedding. Initlialized with a small random value.
        self.dropout = nn.Dropout(emb_dropout) #Dropout layer for embeddings
        self.blocks = nn.ModuleList([ #Builds a list of transformer blocks. Each containning multihead attention and ffl.
            TransformerBlock(d_model, num_heads, dropout=blk_dropout) for _ in range(num_blocks)
        ])
        self.head = nn.Sequential( # Final linear head for classification, normalizing CLS token and then linear layer for final output.
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, X):
        X = self.patch_embedding(X) # (Batch, patches/tokens - 1, d_model)
        cls = self.cls_token.expand(X.shape[0], -1, -1) #Expands CLS token so it can be used in cat (cat dosent brodcast)
        X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding) #Adds CLS token as the first one in tensor
        attention_weights = [] # Creates an empty list for the attention weights of each block
        for block in self.blocks: #Goes through each block in the self.blocks list
            X, MHA_weights = block(X)
            attention_weights.append(MHA_weights)
        return self.head(X[:, 0, :]), attention_weights

