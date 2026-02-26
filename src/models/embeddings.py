import math
from typing import List, Dict, Tuple

import torch
import torch.nn as nn


class SimpleTokenizer:
    """학습용: 공백 기준 토크나이저 + 간단 vocab 관리."""

    PAD = "[PAD]"
    UNK = "[UNK]"

    def __init__(self, lower: bool = True):
        self.lower = lower
        self.stoi: Dict[str, int] = {self.PAD: 0, self.UNK: 1}  #token to index로 변환하는 딕셔너리 생성
        self.itos: List[str] = [self.PAD, self.UNK] #index to token으로 변환하는 리스트 생성, PAD와 UNK 토큰이 먼저 추가되어 있음
        #itos[0] = PAD, itos[1] = UNK

    def _normalize(self, text: str) -> str:
        return text.lower() if self.lower else text #소문자 변환 여부에 따라 텍스트를 소문자로 변환하거나 그대로 반환

    def tokenize(self, text: str) -> List[str]:
        return self._normalize(text).strip().split() #텍스트를 정규화한 후 양쪽 공백 제거, 공백 기준으로 토큰 분리하여 리스트로 반환

    def build_vocab(self, texts: List[str]) -> None: #후보집합 (texts)에 등장하는 모든 단어들을 순회하면서 vocab에 추가하는 메서드(중복 x)
        for text in texts:
            for tok in self.tokenize(text):
                if tok not in self.stoi:
                    self.stoi[tok] = len(self.itos)
                    self.itos.append(tok)

    def encode(self, text: str) -> List[int]: #문장 -> token id seq로 출력
        return [self.stoi.get(tok, self.stoi[self.UNK]) for tok in self.tokenize(text)]

    def batch_encode(self, texts: List[str], max_len: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(t) for t in texts]
        if max_len is None:
            max_len = max(len(seq) for seq in encoded) if encoded else 0

        batch_size = len(encoded)
        input_ids = torch.full((batch_size, max_len), self.stoi[self.PAD], dtype=torch.long) #패딩 tensor 생성 아래서 idx로 덮음
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

        for i, seq in enumerate(encoded):
            seq = seq[:max_len]
            if len(seq) > 0:
                input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[i, : len(seq)] = True

        return input_ids, attn_mask

    @property
    def vocab_size(self) -> int:
        return len(self.itos)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_seq, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class InputEmbedding(nn.Module):
    """토큰 id -> token embedding + positional encoding."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Transformer 원 논문처럼 embedding scale 적용
        x = self.token_embed(input_ids) * math.sqrt(self.d_model)  # (B, n_seq, d_model)
        x = self.pos_encoding(x)
        return x


if __name__ == "__main__":
    texts = [
        "I love transformers",
        "Transformers are powerful models",
    ]

    tokenizer = SimpleTokenizer(lower=True)
    tokenizer.build_vocab(texts)

    input_ids, attn_mask = tokenizer.batch_encode(texts)
    print("input_ids shape:", input_ids.shape)   # (B, n_seq) 2x4 
    print("attn_mask shape:", attn_mask.shape)   # (B, n_seq)
    print("input_ids:\n", input_ids)

    d_model = 8
    embedder = InputEmbedding(vocab_size=tokenizer.vocab_size, d_model=d_model, max_len=input_ids.size(1))
    X = embedder(input_ids) # token id -> embedding vector + positional encoding

    print("X shape:", X.shape)                   # (B, n_seq, d_model) 2x4x8
    print("X[0, 0]:", X[0, 0]) # I 에 해당하는 토큰의 임베딩 벡터 + positional encoding이 적용된 결과 출력

