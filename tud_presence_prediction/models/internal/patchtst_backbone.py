import torch
import torch.nn as nn
import math

from typing import Optional
from torch import Tensor

from .Time2Vec import Time2Vec

def PositionalEncoding(q_len, hidden_size, normalize=True):
    pe = torch.zeros(q_len, hidden_size)
    position = torch.arange(0, q_len).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_size, 2) * -(math.log(10000.0) / hidden_size)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    if normalize:
        pe = pe - pe.mean()
        pe = pe / (pe.std() * 10)
    return pe

def SinCosPosEncoding(q_len, hidden_size, normalize=True):
    return PositionalEncoding(q_len, hidden_size, normalize)

def Coord2dPosEncoding(q_len, hidden_size, exponential=False, normalize=True, eps=1e-3):
    x = 0.5 if exponential else 1
    for _ in range(100):
        cpe = (
            2
            * (torch.linspace(0, 1, q_len).reshape(-1, 1) ** x)
            * (torch.linspace(0, 1, hidden_size).reshape(1, -1) ** x)
            - 1
        )
        if abs(cpe.mean()) <= eps:
            break
        elif cpe.mean() > eps:
            x += 0.001
        else:
            x -= 0.001
    if normalize:
        cpe = cpe - cpe.mean()
        cpe = cpe / (cpe.std() * 10)
    return cpe

def Coord1dPosEncoding(q_len, exponential=False, normalize=True):
    cpe = (
        2 * (torch.linspace(0, 1, q_len).reshape(-1, 1) ** (0.5 if exponential else 1))
        - 1
    )
    if normalize:
        cpe = cpe - cpe.mean()
        cpe = cpe / (cpe.std() * 10)
    return cpe

def positional_encoding(pe, learn_pe, q_len, d_model):
    if pe is None:
        W_pos = torch.empty((q_len, d_model))
        nn.init.uniform_(W_pos, -0.02, 0.02)
        learn_pe = False
    elif pe == "zero":
        W_pos = torch.empty((q_len, 1))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif pe == "zeros":
        W_pos = torch.empty((q_len, d_model))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif pe in ["normal", "gauss"]:
        W_pos = torch.zeros((q_len, 1))
        torch.nn.init.normal_(W_pos, mean=0.0, std=0.1)
    elif pe == "uniform":
        W_pos = torch.zeros((q_len, 1))
        nn.init.uniform_(W_pos, a=0.0, b=0.1)
    elif pe == "lin1d":
        W_pos = Coord1dPosEncoding(q_len, exponential=False, normalize=True)
    elif pe == "exp1d":
        W_pos = Coord1dPosEncoding(q_len, exponential=True, normalize=True)
    elif pe == "lin2d":
        W_pos = Coord2dPosEncoding(q_len, d_model, exponential=False, normalize=True)
    elif pe == "exp2d":
        W_pos = Coord2dPosEncoding(q_len, d_model, exponential=True, normalize=True)
    elif pe == "sincos":
        W_pos = PositionalEncoding(q_len, d_model, normalize=True)
    else:
        raise ValueError(
            f"{pe} is not a valid positional encoder type. Available types: 'gauss'=='normal', "
            "'zeros', 'zero', 'uniform', 'lin1d', 'exp1d', 'lin2d', 'exp2d', 'sincos', None."
        )
    return nn.Parameter(W_pos, requires_grad=learn_pe)

class RevIN(nn.Module):
    """
    The RevIN class is a custom implementation of a normalization layer, designed for use in neural networks. 
    This class extends nn.Module from PyTorch and provides functionality for both normalizing and denormalizing input data.
    """

    def __init__(self, num_features: int, eps=1e-5, affine=True, subtract_last=False):
        """
        Args:
            num_features (int): 
            The number of features in the input data. This specifies the size of the affine transformation parameters if affine is True.
            
            eps (float, optional): 
            A small constant added to the variance to improve numerical stability during normalization. Defaults to 1e-5.
            
            affine (bool, optional): 
            If True, the layer will have learnable affine parameters (weights and biases). Defaults to True.
            
            subtract_last (bool, optional): 
            If True, normalization is performed by subtracting the last feature from all other features instead of using the mean. Defaults to False.
        """
        
        super().__init__()
        
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x

class TSTiEncoder(nn.Module):
    """
    The TSTiEncoder class is a custom implementation of a transformer-based encoder specifically designed for time series data. 
    This class integrates several advanced features, such as Time2Vec encoding and optional positional encoding, to enhance the model's ability to capture complex patterns in time series.
    """
    
    def __init__(self, c_in, patch_num, patch_len, max_seq_len=1024, n_layers=3, d_model=128, n_heads=16, d_k=None, d_v=None, d_ff=256,
        norm="BatchNorm", attn_dropout=0.0, dropout=0.0, act="gelu", store_attn=False, key_padding_mask="auto", padding_var=None,
        attn_mask=None, res_attention=True, pre_norm=False, pe="zeros", learn_pe=True, verbose=False, use_time2vec=True, **kwargs,
        ):
        
        """
        Args:
            c_in (int): 
            The number of channels or features in the input data.
            
            patch_num (int): 
            The number of patches each sequence is divided into.
            
            patch_len (int): 
            The length of each patch.
            
            max_seq_len, n_layers, d_model, etc.: 
            Parameters typical for configuring a transformer encoder, including sequence length, number of layers, model dimensionality, number of attention heads, and dropout rates.
            
            pe (str): 
            Type of positional encoding ("zeros" if no positional encoding).
            
            learn_pe (bool): 
            Flag to learn positional encoding parameters dynamically.
            
            Time2Vec: 
            A feature encoding method aimed to capture the periodic properties in the time series data.
        """
        
        super().__init__()

        self.patch_num = patch_num
        self.patch_len = patch_len

        # Input encoding
        q_len = patch_num
        self.W_P = nn.Linear(patch_len, d_model)  # Projection of feature vectors onto a d-dim vector space
        self.seq_len = q_len

        # Positional encoding
        self.W_pos = positional_encoding(pe, learn_pe, q_len, d_model)
        
        # Time2Vec encoding
        self.time2vec = Time2Vec(patch_len, d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

        self.use_time2vec = use_time2vec

        # Encoder
        if use_time2vec:
            self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model * 2, nhead=n_heads, dropout=dropout, activation=act, batch_first=True) # For Time2Vec
        else:
            self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dropout=dropout, activation=act, batch_first=True) # Official Code
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=n_layers)

    def forward(self, x) -> Tensor:
        n_vars = x.shape[1]
        
        # Input encoding
        x = x.permute(0, 1, 3, 2)                                                    # x: [bs x nvars x patch_num x patch_len]
        if self.use_time2vec:
            x = self.time2vec(x)                                                     # x: [bs x nvars x patch_num x 2*d_model]
        else:
            x = self.W_P(x)                                                          # x: [bs x nvars x patch_num x d_model]

        u = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))      # u: [bs * nvars x patch_num x 2*d_model or d_model]
        if self.use_time2vec:
            u = self.dropout(u)                                                      # u: [bs * nvars x patch_num x 2*d_model]
        else:
            u = self.dropout(u + self.W_pos)                                         # u: [bs * nvars x patch_num x d_model]

        # Encoder
        z = self.encoder(u)                                                       # z: [bs * nvars x patch_num x 2*d_model]
        z = torch.reshape(z, (-1, n_vars, z.shape[-2], z.shape[-1]))              # z: [bs x nvars x patch_num x 2*d_model]
        z = z.permute(0, 1, 3, 2)                                                 # z: [bs x nvars x 2*d_model x patch_num]

        return z

class Flatten_Head(nn.Module):
    """
    The Flatten_Head class in PyTorch is a specialized neural network module designed for flattening and linearly transforming multidimensional time series data into a target window size. 
    This module is particularly useful for tasks that involve predictions over multiple future time steps.
    """
    
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        
        """
        Args:
            individual (bool): 
            Determines whether separate linear transformations should be applied to each variable in the input data. If True, each variable gets its own set of linear, flatten, and dropout layers.
            
            n_vars (int): 
            The number of variables in the input data. This is used to define the number of separate modules when individual is True.
            
            nf (int): 
            The number of features in the flattened input that each linear layer will receive. This typically corresponds to the flattened dimensions of the input tensor.
            
            target_window (int): 
            The size of the output window for each variable, representing the number of time steps to predict.
            
            head_dropout (float): 
            The dropout rate to apply to the output of the linear transformation to prevent overfitting.
        """
        
        super().__init__()

        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for _ in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears.append(nn.Linear(nf, target_window))
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.target_window=target_window
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])     # z: [bs x 2*d_model * patch_num]
                z = self.linears[i](z)                  # z: [bs x target_window]
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)               # x: [bs x nvars x target_window]
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x

class PatchTST_backbone(nn.Module):
    """
    The PatchTST_backbone class is a comprehensive neural network module designed for time series data processing, built using PyTorch. 
    This class embodies a sophisticated model architecture that combines multiple components, such as reversible instance normalization (RevIN), patch-based encoding, and a transformer encoder (TSTiEncoder), with a versatile output head that can be customized for specific tasks.
    """
    
    def __init__(self, c_in: int, context_window: int, target_window: int, patch_len: int, stride: int, max_seq_len: Optional[int] = 1024,
        n_layers: int = 3, d_model: int = 128, n_heads: int = 16, d_k: Optional[int] = None, d_v: Optional[int] = None, d_ff: int = 256,
        norm: str = "BatchNorm", attn_dropout: float = 0.0, dropout: float = 0.0, act: str = "gelu", key_padding_mask: bool = "auto",
        padding_var: Optional[int] = None, attn_mask: Optional[Tensor] = None, res_attention: bool = True, pre_norm: bool = False,
        store_attn: bool = False, pe: str = "zeros", learn_pe: bool = True, fc_dropout: float = 0.0, head_dropout=0, padding_patch=None,
        pretrain_head: bool = False, head_type="flatten", individual=False, revin=True, affine=True, subtract_last=False, verbose: bool = False,
        use_time2vec=True,
        **kwargs,
        ):
        
        
        super().__init__()

        # RevIn
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch
        patch_num = int((context_window - patch_len) / stride + 1)
        if padding_patch == "end":
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            patch_num += 1

        # Backbone
        self.backbone = TSTiEncoder(c_in, patch_num=patch_num, patch_len=patch_len, max_seq_len=max_seq_len, n_layers=n_layers,
            d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, attn_dropout=attn_dropout, dropout=dropout, act=act,
            key_padding_mask=key_padding_mask,padding_var=padding_var,attn_mask=attn_mask,res_attention=res_attention,
            pre_norm=pre_norm, store_attn=store_attn, pe=pe, learn_pe=learn_pe, verbose=verbose, use_time2vec=use_time2vec,
            **kwargs,
            )

        # Head
        if use_time2vec:
            self.head_nf = d_model * 2 * patch_num 
        else:
            self.head_nf = d_model * patch_num
        self.n_vars = c_in
        self.pretrain_head = pretrain_head
        self.head_type = head_type
        self.individual = individual

        if self.pretrain_head:
            self.head = self.create_pretrain_head(self.head_nf, c_in, fc_dropout)
        elif head_type == "flatten":
            self.head = Flatten_Head(
                self.individual,
                self.n_vars,
                self.head_nf,
                target_window,
                head_dropout=head_dropout,
            )

    def forward(self, z):
        # Normalization
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)

        # Patching
        if self.padding_patch == "end":
            z = self.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)           # z: [bs x nvars x patch_num x patch_len]
        z = z.permute(0, 1, 3, 2)                                                   # z: [bs x nvars x patch_len x patch_num]

        # Backbone
        z = self.backbone(z)                                                        # z: [bs x nvars x 2*d_model x patch_num]
        z = self.head(z)                                                            # z: [bs x nvars x target_window]

        # Denormalization
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, "denorm")
            z = z.permute(0, 2, 1)
        return z

    def create_pretrain_head(self, head_nf, vars, dropout):
        return nn.Sequential(nn.Dropout(dropout), nn.Conv1d(head_nf, vars, 1))
