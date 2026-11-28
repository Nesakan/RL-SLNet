import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from hybrid_slnet.utils.revin import RevIN


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, start_pos=0, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        self.start_pos = start_pos

    def forward(self, x):
        pos = self.pe[:, self.start_pos:x.size(1) + self.start_pos].unsqueeze(2)
        return pos


class TokenEmbedding(nn.Module):
    def __init__(self, channel, d_model, start_pos=0):
        super(TokenEmbedding, self).__init__()
        bias = (start_pos == 0)
        self.tokenConv = nn.Conv2d(in_channels=channel, out_channels=d_model,
                                   kernel_size=1, padding=0, bias=bias)

    def forward(self, x):
        return self.tokenConv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class DataEmbedding(nn.Module):
    def __init__(self, channel, d_model, start_pos=0):
        super(DataEmbedding, self).__init__()
        self.value_embedding = TokenEmbedding(channel=channel, d_model=d_model, start_pos=start_pos)
        self.position_embedding = PositionalEmbedding(d_model=d_model, start_pos=start_pos)

    def forward(self, x):
        return self.value_embedding(x) + self.position_embedding(x)


class DataEmbeddingL(nn.Module):
    def __init__(self, patch, d_model):
        super(DataEmbeddingL, self).__init__()
        self.patch = patch
        self.value_embedding = nn.Linear(patch, d_model)
        self.pre_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, V = x.shape
        x = x.transpose(1, 2).contiguous().view(B, V, -1, self.patch)
        return self.pre_norm(self.value_embedding(x))


class Attn_PatchLevel(nn.Module):
    def __init__(self, d_model, dropout=0.1, head=4):
        super(Attn_PatchLevel, self).__init__()
        self.head = head
        self.query_projection = nn.Linear(d_model, d_model)
        self.kv_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        B, V, P, D = queries.shape
        _, _, S, D = keys.shape

        if self.head == 1:
            q = self.query_projection(queries)
            k = self.kv_projection(keys)
            v = self.kv_projection(values)
            scale = 1.0 / math.sqrt(D)
            scores = torch.einsum("bvpd,bvsd->bvps", q, k)
            attn = self.dropout(torch.softmax(scale * scores, dim=-1))
            out = torch.einsum("bvps,bvsd->bvpd", attn, v)
        else:
            H = self.head
            d = D // H
            q = self.query_projection(queries).contiguous().view(B, V, P, H, d)
            k = self.kv_projection(keys).contiguous().view(B, V, S, H, d)
            v = self.kv_projection(values).contiguous().view(B, V, S, H, d)
            scale = 1.0 / math.sqrt(d)
            scores = torch.einsum("bvphd,bvshd->bvhps", q, k)
            attn = self.dropout(torch.softmax(scale * scores, dim=-1))
            out = torch.einsum("bvhps,bvshd->bvphd", attn, v)
            out = out.contiguous().view(B, V, P, -1)

        return self.out_projection(out)


class Encoder_Cross(nn.Module):
    def __init__(self, d_model, dropout=0.1, split=False):
        super(Encoder_Cross, self).__init__()
        self.patch_dim = d_model
        self.attn1 = Attn_PatchLevel(self.patch_dim, dropout)
        self.attn2 = Attn_PatchLevel(self.patch_dim, dropout)

        self.activation = nn.GELU()
        self.norm1 = nn.LayerNorm(self.patch_dim)
        self.norm2 = nn.LayerNorm(self.patch_dim)
        self.norm3 = nn.LayerNorm(self.patch_dim)
        self.norm4 = nn.LayerNorm(self.patch_dim)

        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(self.patch_dim, 2 * self.patch_dim)
        self.linear2 = nn.Linear(2 * self.patch_dim, self.patch_dim)
        self.linear3 = nn.Linear(self.patch_dim, 2 * self.patch_dim)
        self.linear4 = nn.Linear(2 * self.patch_dim, self.patch_dim)
        self.transfer_linear = nn.Linear(self.patch_dim * 2, self.patch_dim)
        self.split = split

    def forward(self, x):
        B, V, P, D = x.shape
        m = self.dropout(self.attn1(x, x, x))
        x = self.norm1(x + m)
        y = self.activation(self.linear1(x.clone()))
        x = x + self.dropout(self.linear2(y))

        x = self.norm2(x).permute(0, 2, 1, 3)  # B, P, V, D
        n = self.dropout(self.attn2(x, x, x))
        x = self.norm3(x + n)
        z = self.activation(self.linear3(x.clone()))
        x = x + self.dropout(self.linear4(z))
        x = self.norm4(x)
        x_out = x.permute(0, 2, 1, 3)  # B, V, P, D

        if self.split:
            x_next = x_out.contiguous().view(B, V, P // 2, 2 * D)
            x_next = self.transfer_linear(x_next)
        else:
            x_next = x_out

        return x_out, x_next


class Long_Encoder(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(Long_Encoder, self).__init__()
        self.patch_dim = d_model
        self.attn1 = Attn_PatchLevel(self.patch_dim, dropout)
        self.attn2 = Attn_PatchLevel(self.patch_dim, dropout)

        self.activation = nn.GELU()
        self.norm1 = nn.LayerNorm(self.patch_dim)
        self.norm2 = nn.LayerNorm(self.patch_dim)
        self.norm3 = nn.LayerNorm(self.patch_dim)
        self.norm4 = nn.LayerNorm(self.patch_dim)

        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(self.patch_dim, 2 * self.patch_dim)
        self.linear2 = nn.Linear(2 * self.patch_dim, self.patch_dim)
        self.linear3 = nn.Linear(self.patch_dim, 2 * self.patch_dim)
        self.linear4 = nn.Linear(2 * self.patch_dim, self.patch_dim)

    def forward(self, x, y):
        y = y.permute(0, 2, 1, 3)  # B, P, V, D
        y = self.norm1(y + self.dropout(self.attn1(y, y, y)))
        n = self.activation(self.linear1(y.clone()))
        y = y + self.dropout(self.linear2(n))
        y = self.norm2(y).permute(0, 2, 1, 3)  # B, V, P, D

        m = self.dropout(self.attn2(x, y, y))
        x = self.norm3(x + m)
        z = self.activation(self.linear3(x.clone()))
        x = x + self.dropout(self.linear4(z))
        return self.norm4(x)


class Decoder(nn.Module):
    def __init__(self, d_model, dropout=0.1, split=False):
        super(Decoder, self).__init__()
        self.patch_dim = d_model
        self.attn = Attn_PatchLevel(self.patch_dim, dropout)

        self.activation = nn.GELU()
        self.norm1 = nn.LayerNorm(self.patch_dim)
        self.norm2 = nn.LayerNorm(self.patch_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(self.patch_dim, 2 * self.patch_dim)
        self.linear2 = nn.Linear(2 * self.patch_dim, self.patch_dim)
        self.transfer_linear = nn.Linear(self.patch_dim // 2, self.patch_dim)
        self.split = split

    def forward(self, x, y):
        B, V, P, D = x.shape
        attn_x = self.attn(x, y, y)
        x = self.norm1(x + self.dropout(attn_x))
        z = self.activation(self.linear1(x.clone()))
        x = x + self.dropout(self.linear2(z))
        x = self.norm2(x)

        if self.split:
            x = x.contiguous().view(B, V, P * 2, D // 2)
            x = self.transfer_linear(x)

        return x


class EncoderProcess(nn.Module):
    def __init__(self, input_len, layer_num, patch_size, d_model=4, dropout=0.05):
        super(EncoderProcess, self).__init__()
        self.input_len = input_len
        self.patch_size = patch_size
        self.layer_num = layer_num
        self.d_model = d_model

        self.Embed1 = DataEmbedding(1, d_model)

        self.encoders1 = nn.ModuleList(
            [Encoder_Cross(patch_size[0] * d_model, dropout, split=True) for _ in range(layer_num - 1)] +
            [Encoder_Cross(patch_size[0] * d_model, dropout, split=False)]
        )

        self.Embedl1 = DataEmbeddingL(patch_size[1], patch_size[0] * d_model)
        self.Embedl2 = DataEmbeddingL(patch_size[2], patch_size[0] * d_model)
        if len(self.patch_size) >= 4:
            self.Embedl3 = DataEmbeddingL(patch_size[3], patch_size[0] * d_model)

        self.Lencoders = nn.ModuleList([
            Long_Encoder(patch_size[0] * d_model, dropout) for _ in range(2 + layer_num)
        ])

    def forward(self, x_enc, x_long_1, x_long_2, x_long_3=None):
        x_enc = self.Embed1(x_enc.unsqueeze(-1)).transpose(1, 2)
        B, V, L, D = x_enc.shape
        x_patch_attn = x_enc.contiguous().view(B, V, -1, self.patch_size[0] * D)

        x_lenc_1 = self.Embedl1(x_long_1)
        x_lenc_2 = self.Embedl2(x_long_2)
        if x_long_3 is not None and hasattr(self, 'Embedl3'):
            x_lenc_3 = self.Embedl3(x_long_3)
            x_lenc_2 = self.Lencoders[0](x_lenc_2, x_lenc_3)
        x_lenc_1 = self.Lencoders[1](x_lenc_1, x_lenc_2)

        encoder_out_list = []
        for i in range(self.layer_num):
            x_out, x_patch_attn = self.encoders1[i](x_patch_attn)
            x_out_l = self.Lencoders[i + 2](x_out, x_lenc_1)
            x_out = torch.cat([x_out.clone(), x_out_l], dim=-2)
            encoder_out_list.append(x_out)

        return encoder_out_list


class DecoderProcess(nn.Module):
    def __init__(self, input_len, layer_num=3, patch_size=12, d_model=4, dropout=0.05):
        super(DecoderProcess, self).__init__()
        self.patch_size = patch_size
        self.layer_num = layer_num
        self.d_model = d_model // (2 ** (self.layer_num - 1))
        self.b_patch_size = self.patch_size * (2 ** (self.layer_num - 1))

        self.decoders1 = nn.ModuleList(
            [Decoder(self.patch_size * d_model, dropout, split=True) for _ in range(layer_num - 1)] +
            [Decoder(self.patch_size * d_model, dropout, split=False)]
        )

        self.projection_out = nn.Linear(d_model, 1)
        self.projection_repr = nn.Linear(d_model, self.d_model)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, enc_list, y_dec):
        B, V, L, D = y_dec.shape
        y_dec = y_dec.contiguous().view(B, V, -1, self.b_patch_size * self.d_model)

        for i in range(self.layer_num):
            y_dec = self.decoders1[i](y_dec, enc_list[-1 - i])

        y_dec = y_dec.contiguous().view(B, V, L, -1)
        x_out = self.projection_out(y_dec)
        y_repr = self.norm(self.projection_repr(y_dec))
        return x_out, y_repr


class SLNetBackbone(nn.Module):
    """
    SLNet deep learning backbone with exposed latent embeddings and tokenization.
    """
    def __init__(self, pred_len, layer_num, basic_input,
                 patch_size, boundary, bins=100, d_model=32, dropout=0.05):
        super(SLNetBackbone, self).__init__()
        self.basic_input = basic_input
        self.pred_len = pred_len
        self.patch_size = patch_size
        self.boundary = boundary
        self.layer_num = layer_num
        self.bins = bins
        self.d_model = d_model

        self.dec_d_model = d_model // (2 ** (self.layer_num - 1))
        self.b_patch_size = self.patch_size[0] * (2 ** (self.layer_num - 1))

        self.revin = RevIN()
        self.Embed = nn.Linear(1, self.dec_d_model)
        self.Embed_norm = nn.LayerNorm(self.dec_d_model)
        self.Dec_pos = PositionalEmbedding(self.dec_d_model)
        self.dropout = nn.Dropout(dropout)

        self.Encoder = EncoderProcess(basic_input, layer_num, patch_size, d_model, dropout)
        self.Decoder = DecoderProcess(basic_input, layer_num, patch_size[0], d_model, dropout)

    def forward(self, x, GT=None, return_latent=False):
        """
        Forward pass.
        :param x: Super-long input tensor [B, L_in, V]
        :param GT: Ground truth future sequence [B, h, V] (optional)
        :param return_latent: If True, returns rich latent representations for RL state
        """
        if x.ndim == 2:
            x = x.unsqueeze(0)
        B, _, V = x.shape

        # Reversible Instance Normalization
        self.revin(x[:, -self.boundary[0]:, :], 'stats')
        x_enc = self.revin(x[:, -self.boundary[0]:, :], 'norm')

        if len(self.boundary) >= 2:
            x_long_1 = self.revin(x[:, -self.boundary[0]:, :], 'norm')
            x_long_2 = self.revin(x[:, -self.boundary[1]:, :], 'norm')
            last_p = self.patch_size[-1]
            x_long_3 = self.revin(x[:, -last_p * (x.shape[1] // last_p):, :], 'norm')
        else:
            x_long_1 = self.revin(x[:, -self.boundary[0]:, :], 'norm')
            last_p = self.patch_size[-1]
            x_long_2 = self.revin(x[:, -last_p * (x.shape[1] // last_p):, :], 'norm')
            x_long_3 = None

        # Tokenization dictionary construction
        data_max = torch.max(x_long_1, dim=1, keepdim=True)[0]
        data_min = torch.min(x_long_1, dim=1, keepdim=True)[0]
        data_interval = ((data_max - data_min) / self.bins).expand(B, self.bins, V)
        word = torch.cumsum(data_interval, dim=1) + data_min
        word = torch.cat([data_min, word], dim=1).unsqueeze(-1)
        word_embed = self.dropout(self.Embed_norm(self.Embed(word)))  # [B, bins + 1, V, D_dec]

        # Encoder forward
        enc_list = self.Encoder(x_enc, x_long_1, x_long_2, x_long_3)

        # Decoder initialization
        y_init = torch.zeros([B, self.pred_len, V], device=x.device)
        y_dec = self.Embed(y_init.unsqueeze(-1)) + self.Dec_pos(y_init)

        # Decoder forward
        x_out, y_repr = self.Decoder(enc_list, y_dec.transpose(1, 2))  # x_out: [B, V, h, 1], y_repr: [B, V, h, D_dec]

        # Detokenization: token matching scores
        match_score = torch.einsum("bvld,bnvd->bvln", y_repr, word_embed)  # [B, V, h, bins + 1]

        # Denormalize predictions
        pred = self.revin(x_out.squeeze(-1).transpose(1, 2), 'denorm')  # [B, h, V]

        # Compute confidence scores
        match_probs = torch.softmax(match_score.transpose(1, 2), dim=-1)  # [B, h, V, bins + 1]
        best_val, best_idx = match_probs.max(dim=-1)  # [B, h, V]

        results = {
            'pred': pred,
            'confidence': best_val,
            'match_probs': match_probs,
            'best_idx': best_idx,
            'y_repr': y_repr,         # [B, V, h, D_dec]
            'word_embed': word_embed  # [B, bins+1, V, D_dec]
        }

        if GT is not None:
            # Quantize GT for classification loss
            GT_norm = self.revin(GT, 'norm')
            GT_max = data_max.expand(B, self.pred_len, V)
            GT_min = data_min.expand(B, self.pred_len, V)
            GT_clamped = torch.clamp(GT_norm, min=GT_min, max=GT_max)
            GT_quant = torch.round(self.bins * (GT_clamped - GT_min) / (GT_max - GT_min + 1e-6))
            results['gt_quant'] = GT_quant.transpose(1, 2).long()  # [B, V, h]
            results['match_score_raw'] = match_score

        return results
