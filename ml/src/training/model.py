"""
ml/src/training/model.py
CNN Encoder + LSTM Decoder with Bahdanau Attention — pure PyTorch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Attention(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.W_feat   = nn.Linear(feat_dim, attn_dim)
        self.W_hidden = nn.Linear(hidden_dim, attn_dim)
        self.V        = nn.Linear(attn_dim, 1)

    def forward(self, feat, hidden):
        # feat: (B, feat_dim), hidden: (B, hidden_dim)
        score = self.V(torch.tanh(
            self.W_feat(feat) + self.W_hidden(hidden)
        ))                                      # (B, 1)
        alpha   = torch.sigmoid(score)          # (B, 1)
        context = alpha * feat                  # (B, feat_dim)
        return context, alpha


class Encoder(nn.Module):
    """Projects 2048-d ResNet features into embed_dim."""
    def __init__(self, feat_dim: int = 2048, embed_dim: int = 256):
        super().__init__()
        self.fc  = nn.Linear(feat_dim, embed_dim)
        self.bn  = nn.BatchNorm1d(embed_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.fc(x)))   # (B, embed_dim)


class Decoder(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int,
                 vocab_size: int, feat_dim: int = 256,
                 attn_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed     = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = Attention(feat_dim, hidden_dim, attn_dim)
        self.lstm      = nn.LSTMCell(embed_dim + feat_dim, hidden_dim)
        self.fc_out    = nn.Linear(hidden_dim, vocab_size)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, enc_out, captions):
        """
        Teacher-forcing pass.
        enc_out  : (B, feat_dim)
        captions : (B, T)  — includes <start>, excludes last token
        Returns logits (B, T-1, vocab_size)
        """
        B       = enc_out.size(0)
        T       = captions.size(1) - 1
        h = torch.zeros(B, self.hidden_dim).to(enc_out.device)
        c = torch.zeros(B, self.hidden_dim).to(enc_out.device)
        embs    = self.dropout(self.embed(captions))   # (B, T+1, embed_dim)
        outputs = []

        for t in range(T):
            ctx, _  = self.attention(enc_out, h)
            inp     = torch.cat([embs[:, t, :], ctx], dim=1)
            h, c    = self.lstm(inp, (h, c))
            outputs.append(self.fc_out(self.dropout(h)).unsqueeze(1))

        return torch.cat(outputs, dim=1)               # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, enc_out, start_id: int, end_id: int,
                 max_len: int = 50, beam_width: int = 3) -> list:
        """Beam search for a single image."""
        device  = enc_out.device
        h = torch.zeros(1, self.hidden_dim).to(device)
        c = torch.zeros(1, self.hidden_dim).to(device)

        beams     = [(0.0, [start_id], h, c)]
        completed = []

        for _ in range(max_len):
            candidates = []
            for score, seq, h_, c_ in beams:
                token    = torch.tensor([[seq[-1]]]).to(device)
                emb      = self.embed(token).squeeze(1)         # (1, embed_dim)
                ctx, _   = self.attention(enc_out, h_)
                h_n, c_n = self.lstm(torch.cat([emb, ctx], 1), (h_, c_))
                log_p    = F.log_softmax(self.fc_out(h_n), dim=-1)
                topv, topi = log_p.topk(beam_width)

                for v, i in zip(topv[0], topi[0]):
                    i = i.item()
                    ns = score + v.item()
                    nseq = seq + [i]
                    if i == end_id:
                        completed.append((ns, nseq))
                    else:
                        candidates.append((ns, nseq, h_n, c_n))

            beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:beam_width]
            if not beams:
                break

        if completed:
            return sorted(completed, key=lambda x: x[0], reverse=True)[0][1]
        return beams[0][1] if beams else [start_id]


class CaptionModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256,
                 hidden_dim: int = 512, feat_dim: int = 2048):
        super().__init__()
        self.encoder = Encoder(feat_dim, embed_dim)
        self.decoder = Decoder(embed_dim, hidden_dim, vocab_size, embed_dim)

    def forward(self, features, captions):
        enc = self.encoder(features)
        return self.decoder(enc, captions)

    def generate(self, features, vocab, max_len=50, beam_width=3):
        enc = self.encoder(features)
        ids = self.decoder.generate(
            enc, vocab.START, vocab.END, max_len, beam_width)
        return vocab.decode(ids)
