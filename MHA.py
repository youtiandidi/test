import torch
import torch.nn as nn
import math

class MHA(nn.Module):
    def __init__(self,d_model,nums_head):
        super().__init()
        self.d_model = d_model
        self.nums_head = nums_head
        assert d_model % nums_head == 0
        self.d_k = d_model // nums_head

        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.W_o = nn.Linear(d_model,d_model)

        self.cache_k = None
        self.cache_v = None
    def forward(self,x,mask = None,use_cache = None):
        batch_size,seq_len,dim = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        Q = Q.view(batch_size, seq_len, self.nums_head, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.nums_head, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.nums_head, self.d_k).transpose(1, 2)

        if use_cache:
            if self.cache_k is not None:
                self.cache_k = torch.cat([self.cache_k,K],dim = -2)
                self.cache_v = torch.cat([self.cache_v,V],dim = -2)
            else:
                self.cache_k = K
                self.cache_v = V
            K = self.cache_k
            V = self.cache_v
        scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask==0,float('-inf'))
        attn = torch.softmax(scores,dim = -1)
        output = torch.matmul(attn,V)
        output = output.transpose(1,2).contiguous().view(batch_size,seq_len,self.d_model)
        output = self.W_o(output)
        return output