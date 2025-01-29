import torch
import torch.nn as nn
import pytorch_lightning as pl
import math

from typing import Optional
from torch import Tensor
from .internal.patchtst_backbone import PatchTST_backbone
from .internal.model_util import model_util
from tud_presence_prediction.helpers.profiling.time_profiling import TimeProfiler

class PatchTST(pl.LightningModule):
    
    def __init__(self, 
                 future_unknown_feature_count, future_known_covariate_feature_count, input_dim_3, add_day_feature=False, hidden_dim=10, 
                 window_size=1, use_mask="custom step", pos_weight=1, use_optimizer="Adam", optimizer_beta1=None, optimizer_beta2=None, 
                 weight_decay=None, fixed_learning_rate=0.001, log_LR=True, use_LR_scheduler=True, LR_scheduler_min=0.000000175, 
                 LR_scheduler_max=0.0007, LR_scheduler_convergence=0.00016, LR_increase_phase_percentage=0.05, e_layers = 6, n_heads = 4, 
                 d_ff = 256, dropout = 0.1, fc_dropout = 0.2, head_dropout = 0.1, patch_len = 10, stride = 7, padding_patch = None, revin = False,
                 affine = True,subtract_last = False,individual = False,max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, 
                 d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0., act:str="gelu", key_padding_mask:bool='auto',
                 padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True, pre_norm:bool=False, store_attn:bool=False,
                 learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, 
                 #enc_in = 2,  # Number of input features/channels
                 use_time2vec=True,
                 pe:str='gauss',      # Works when use_time2vec is False
                 seq_len = 16 * 52,   # Length of the input sequences
                 pred_len = 16 * 52,  # Prediction length, here same as seq_len
                 **kwargs
                 ):

        
        super().__init__()
        
        self.use_mask = use_mask
        self.add_day_feature = add_day_feature
        self.use_optimizer = use_optimizer
        self.optimizer_beta1 = optimizer_beta1
        self.optimizer_beta2 = optimizer_beta2
        self.weight_decay = weight_decay
        self.fixed_learning_rate = fixed_learning_rate
        self.log_LR = log_LR
        self.use_LR_scheduler = use_LR_scheduler
        self.LR_scheduler_min = LR_scheduler_min
        self.LR_scheduler_max = LR_scheduler_max
        self.LR_scheduler_convergence = LR_scheduler_convergence
        self.LR_increase_phase_percentage = LR_increase_phase_percentage

        # load parameters
        c_in = future_unknown_feature_count + future_known_covariate_feature_count # + input_dim_3
        context_window = seq_len
        target_window = seq_len

        n_layers = e_layers
        n_heads = n_heads
        if use_time2vec:
            d_model = hidden_dim
        else:
            d_model = hidden_dim * 2
        d_ff = d_ff
        dropout = dropout
        fc_dropout = fc_dropout
        head_dropout = head_dropout

        individual = individual

        patch_len = patch_len
        stride = stride
        padding_patch = padding_patch

        revin = revin
        affine = affine
        subtract_last = subtract_last

        self.pos_weight = torch.tensor([pos_weight]).cuda() if torch.cuda.is_available() else torch.tensor([pos_weight])
        self.loss_fun = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.fc = nn.Linear(c_in, 1)
        self.fc_dropout = nn.Dropout(p = fc_dropout)

        # Instantiate model backbone
        self.model = PatchTST_backbone(c_in=c_in, context_window = context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                                  max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model,
                                  n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                  attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                  pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout, padding_patch = padding_patch,
                                  pretrain_head=pretrain_head, head_type=head_type, individual=individual, revin=revin, affine=affine,
                                  subtract_last=subtract_last, verbose=verbose, use_time2vec=use_time2vec, **kwargs)
        
        model_util.configure_logging(self, log_lr = self.log_LR)
        self.save_hyperparameters()
        
        
    def forward(self, x, x_add=None, batch_idx=None):       # x: [Batch, Day, Time, Channel_x] # x_add: [Batch, Day, Time, Channel_x_add]
        
        if x_add == None: 
            x, x_add, label = x
        
        if self.add_day_feature == True:
            sequence_length = x_add.size(-3)
            positional_values = torch.tensor([day_encoding/(sequence_length - 1) for day_encoding in range(0, sequence_length)], device=x_add.device)
            new_feature_tensor = torch.zeros((*x_add.shape[:-2], 1, 1), device=x_add.device)
            new_feature_tensor[..., :, 0, 0] = positional_values

            repititions = [1 for each_ in new_feature_tensor.shape]
            repititions[-2] = x_add.shape[-2]
            new_feature_tensor = new_feature_tensor.repeat(*repititions)
            
            x_add = torch.cat((x_add, new_feature_tensor), -1)
        
        x = torch.cat((x, x_add), dim = -1) # Concatenate x and x_add along the last dimension (dim=3)  x: [Batch, Day, Time, Channel_x + Channel_x_add]
        
        prev_size = x.size()
        
        x = x.flatten(-3, -2)   # x: [Batch, Input length, Channel]
        if x.dim() < 3:         # Check if the batch dimension is missing
            x = x.unsqueeze(0)  # Add the batch dimension for evaluation
        x = x.permute(0,2,1)    # x: [Batch, Channel, Input length]
        x = self.model(x)
        x = x.permute(0,2,1)    # x: [Batch, Pred length, Channel]
        x = x.view(prev_size)   # x: [Batch, Day, Time, Channel_x + Channel_x_add]
        x = self.fc(x)          # x: [Batch, Day, Time, 1]
        x = self.fc_dropout(x)
        
        return x
    
    def training_step(self, batch, batch_idx):
        
        x, x_add, target = batch
        pred = self(x, x_add, batch_idx)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (torch.sigmoid(pred) > 0.5).int()
        filtered_binary_pred = binary_pred[mask]

        model_util.log(self, loss, filtered_binary_pred, filtered_target, "train")
        model_util.batch_step(self, self.log_LR, self.use_LR_scheduler)

        return loss

    def validation_step(self, batch, batch_idx):
        
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (torch.sigmoid(pred) > 0.5).int()
        filtered_binary_pred = binary_pred[mask]
        
        model_util.log(self, loss, filtered_binary_pred, filtered_target, "val")

        return {'val_loss': loss}

    def configure_optimizers(self):
        
        # Transformer test notes:
        # LR_scheduler_max default: 0.0007 # suggested by LR finder: 0.03, 0.015, 0.00007; suggested by "Attention is all you need": 0.0007; the original paper for the OneCycleLR called "Super convergence: [...]" suggests very high values up to 6, but that likely doesn't translate 1:1 into PyTorch implementation
        # LR_scheduler_min default: 0.000000175 # suggested by "Attention is all you need": 0.000000175 
        # LR_scheduler_convergence default: 0.00016 # suggested by "Attention is all you need": degressivly decreasing value, lower than max_lr. This value is arbitrarily sampled from the formula when assuming that the total training duration is roughly 20 times as long as the warmup phase
        
        return model_util.configure_optimizers(self, self.use_optimizer, (self.optimizer_beta1, self.optimizer_beta2), self.weight_decay, self.use_LR_scheduler, 
                                               self.LR_increase_phase_percentage, self.LR_scheduler_min, self.LR_scheduler_max, self.LR_scheduler_convergence, 
                                               self.fixed_learning_rate)
