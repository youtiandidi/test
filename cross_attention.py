import torch
import torch.nn as nn
import math

class CrossAttention(nn.Module):
    def __init__(self,embed_dim):
        super().__init()
        self.embed_dim = embed_dim

        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)

    def forward(self,x_q,x_kv,mask = None):
        Q = self.W_q(x_q)
        K = self.W_k(x_kv)
        V = self.W_v(x_kv)

        K_transposed = K.transpose(-2,-1)

        scores = torch.matmul(Q,K_transposed)

        d_k = self.embed_dim

        scores = scores / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0,float('-inf'))

        attn_weight = torch.softmax(scores,dim=-1)

        output = torch.matmul(attn_weight,V)

        return output