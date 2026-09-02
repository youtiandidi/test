import torch
import torch.nn as nn
import math

class GQA(nn.Module):
    def __init__(self,d_model,nums_head,nums_kv_head):
        super().__init()
        self.d_model = d_model
        self.nums_head = nums_head
        self.nums_kv_head = nums_kv_head

        assert d_model % nums_head == 0
        assert nums_head % nums_kv_head == 0

        self.group = nums_head // nums_kv_head
        self.d_head = d_model // nums_head

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, self.nums_kv_head * self.d_head)
        self.W_v = nn.Linear(d_model, self.nums_kv_head * self.d_head)
        self.W_o = nn.Linear(d_model, d_model)

        self.cache_k = None
        self.cache_v = None

    def forward(self,x,mask = None,use_cache = None):
        batch_size,seq_len,_ = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(batch_size, seq_len, self.nums_head, self.d_head).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.nums_kv_head, self.d_head).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.nums_kv_head, self.d_head).transpose(1, 2)

        if use_cache:
            if self.cache_k is not None:
                self.cache_k = torch.cat([self.cache_k,K],dim = 2)
                self.cache_v = torch.cat([self.cache_v,V],dim = 2)
            else:
                self.cache_k = K
                self.cache_v = V
            K = self.cache_k
            V = self.cache_v

        K = K.repeat_interleave(self.group,dim = 1)
        V = V.repeat_interleave(self.group,dim = 1)

        scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(self.d_head)

        if mask is not None:
            scores = scores.masked_fill(mask == 0,float('-inf'))

        attn = torch.softmax(scores,dim = -1)
        output = torch.matmul(attn,V)
        output = output.transpose(1,2).contiguous().view(batch_size,seq_len,self.d_model)

        return self.W_o(output)