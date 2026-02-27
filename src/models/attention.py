import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class MultiHeadAttention(nn.Module): #논문에서 d_mdoel = 512, h=8, dk=dv=dmodel/h=64 -> dv를 h head로 concat해서 d_model로 맞춤
    def __init__(self,d_model:int, h : int, dQ, dK, dropout:float=0.1): #h: num_heads
        super().__init__() # 부모 클래스 nn.Module의 초기화 메서드 호출
        self.d_model = d_model
        self.dQ = dQ
        self.dK = dK
        self.h = h
        self.dV = d_model // h
        

        self.WQ = nn.Linear(d_model, h * self.dQ, bias = False ) #h개의 헤드에 해당하는 모든 WQ 행렬들을 하나의 큰 행렬로 구현(메모리 효율적)
        self.WK = nn.Linear(d_model, h * self.dK, bias = False) 
        self.WV = nn.Linear(d_model, h * self.dV, bias = False)
        #입력 X의 shape이 (B, n_seq, d_model)
        #WQ, WK, WV의 출력 shape은 (B, n_seq, h * dQ), (B, n_seq, h * dK), (B, n_seq, h * dV)
    
    def forward(self, X1, X2, mask=None):
        Q = self.WQ(X1) # (B, n_seq, h * dQ)
        K = self.WK(X2) # (B, n_seq, h * dK)
        V = self.WV(X2) # (B, n_seq, h * dV)
        #Q, K, V를 h개의 헤드로 분할
        Q = Q.reshape(Q.shape[0], Q.shape[1], self.h, self.dQ).permute(0, 2, 1, 3) # (B, h, n_seq, dQ)
        K = K.reshape(K.shape[0], K.shape[1], self.h, self.dK).permute(0, 2, 1, 3) # (B, h, n_seq, dK)
        V = V.reshape(V.shape[0], V.shape[1], self.h, self.dV).permute(0, 2, 1, 3) # (B, h, n_seq, dV)

        #어텐션 스코어 계산 #matmul은 마지막 두 차원에 대해서만 행렬곱
        scores =torch.matmul(Q, K.transpose(-2,-1))/math.sqrt(self.dK)
        scores = scores.masked_fill(mask==0, -1e9) if mask is not None else scores #마스킹된 위치의 점수를 매우 작은 값으로 설정하여 소프트맥스에서 0에 가까운 확률이 되도록 함
        scores = F.softmax(scores, dim=-1) #어텐션 스코어에 소프트맥스 적용하여 확률로 변환 
        output = torch.matmul(scores, V) # (B, h, n_seq, dV)
        output = output.permute(0, 2, 1, 3).contiguous().reshape(X1.shape[0], X1.shape[1], self.d_model) #d_model 차원으로 concat
        return output


if __name__ == "__main__":
    batch_size = 2
    n_seq = 5 
    d_model = 512
    h = 8
    dQ = dK = dV = 64

    attention = MultiHeadAttention(n_seq, d_model, h, dQ, dK, dV)
    X1 = torch.rand(batch_size, n_seq, d_model) # (B, n_seq, d_model)
    X2 = torch.rand(batch_size, n_seq, d_model) # (B, n_seq, d_model)
    output = attention.forward(X1, X2) # (B, n_seq, d_model)
    print(output.shape)
    print(output)
