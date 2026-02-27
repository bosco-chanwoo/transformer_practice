import torch
import torch.nn as nn
import math
import attention

#layers.py에서 MultiheadAttention을 통해 Encoder / Decoder 레이어 구현
#Encoder Layer는 multihead attention + ffn -> N번 쌓아서 최종 인코더 완성(transformer.py 에서 구현)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dQ, dK, ff_dim, dropout=0.1): #ff_dim은 feed forward network의 hidden layer 차원
        super(EncoderLayer, self).__init__()
        self.self_attn = attention.MultiHeadAttention(d_model, num_heads, dQ, dK, dropout) #Encoder class 불러올 때 h / d_model 지정 -> attention.py의 MultiHeadAttention 클래스의 __init__ 메서드에서 dQ, dK, dV는 d_model // num_heads로 자동 계산됨
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output = self.self_attn(x, x, mask) # (B, n_seq, d_model)
        x = self.norm1(x + self.dropout(attn_output)) #multihead 결과로 나온 벡터(드롭아웃 적용가능)에 기존값 더하고 정규화 
        ffn_output = self.ffn(x) # (B, n_seq, d_model)
        x = self.norm2(x + self.dropout(ffn_output)) #잔차 연결 + 레이어 정규화
        return x
    
#decoder layer 는 masked mh attention -> cross attention -> ffn
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dQ, dK, ff_dim, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = attention.MultiHeadAttention(d_model, num_heads, dQ, dK, dropout)
        self.enc_dec_attn = attention.MultiHeadAttention(d_model, num_heads, dQ, dK, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None): #tgt_mask 미래토큰 마스킹 / src_mask 패딩 마스킹
        attn_output = self.self_attn(x, x, tgt_mask) # (B, n_seq_tgt, d_model) #tgt 마스크는 추후 디코더 학습, 생성에서 t에 따라서 마스크를 부여함
        x = self.norm1(x + self.dropout(attn_output))
        attn_output = self.enc_dec_attn(x, enc_output, src_mask) # (B, n_seq_tgt, d_model) 
        x = self.norm2(x + self.dropout(attn_output))
        ffn_output = self.ffn(x) # (B, n_seq_tgt, d_model)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


if __name__ == "__main__":    
    batch_size = 2
    n_seq = 5
    d_model = 512
    num_heads = 8
    ff_dim = 2048
    dq=dk= 128
    encoder_layer = EncoderLayer(d_model, num_heads, dq, dk, ff_dim)
    decoder_layer = DecoderLayer(d_model, num_heads, dq, dk, ff_dim)
    enc_input = torch.rand(batch_size, n_seq, d_model) # (B, n_seq, d_model)
    enc_output = encoder_layer(enc_input) # (B, n_seq, d_model)
    dec_input = torch.rand(batch_size, n_seq, d_model) # (B, n_seq, d_model)
    dec_output = decoder_layer(dec_input, enc_output) # (B, n_seq, d_model)
    print("Encoder output shape:", enc_output.shape)
    print("Decoder output shape:", dec_output.shape)    
    print("Encoder output:\n", enc_output)
    print("Decoder output:\n", dec_output)