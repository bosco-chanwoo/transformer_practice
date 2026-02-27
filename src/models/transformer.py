import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import attention
import layers
import embeddings

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, dQ=64, dK=64, ff_dim=2048, num_encoder_layers=6, num_decoder_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.input_embedding = embeddings.InputEmbedding(vocab_size, d_model, max_len, dropout)
        self.encoder_layers = nn.ModuleList([layers.EncoderLayer(d_model, num_heads, dQ, dK, ff_dim, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList([layers.DecoderLayer(d_model, num_heads, dQ, dK, ff_dim, dropout) for _ in range(num_decoder_layers)])
        self.output_linear = nn.Linear(d_model, vocab_size)