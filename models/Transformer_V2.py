import torch
import pytorch_lightning as pl

import torch.nn as nn
from sklearn.metrics import precision_score, accuracy_score

from .internal.Time2Vec import Time2Vec

class Transformer_V2(pl.LightningModule):
    def __init__(self, in_dim, weather_dim, input_dim_3, hidden_dim=10, window_size=1, pos_weight=1, batch_first_dim=False, attention_dim_first=True, fixed_learning_rate=0.001, log_LR=True, use_LR_scheduler=True, LR_scheduler_min=0.000000175, LR_scheduler_max=0.0007, LR_scheduler_convergence=0.00016):
        super(Transformer_V2, self).__init__()
        self.time2vec = Time2Vec(in_dim, hidden_dim)
        #self.time2vec=time2vec.Model(activation="sin",hidden_dim=hidden_dim)
        self.transformer = nn.Transformer(hidden_dim * 2, 4, batch_first=batch_first_dim)
        self.weather_embedding = nn.Linear(weather_dim, hidden_dim*2)
        self.pos_weight = torch.tensor([pos_weight]).cuda() if torch.cuda.is_available() else torch.tensor([pos_weight])
        self.loss_fun = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.fc = nn.Linear(hidden_dim*2, 1)

        self.attention_dim_first = attention_dim_first
        self.fixed_learning_rate = fixed_learning_rate
        self.log_LR = log_LR
        self.use_LR_scheduler = use_LR_scheduler
        self.LR_scheduler_min = LR_scheduler_min
        self.LR_scheduler_max = LR_scheduler_max
        self.LR_scheduler_convergence = LR_scheduler_convergence

        self.visual_metrics = dict()
        self.visual_metrics["Training loss"] = []
        self.visual_metrics["Training precision"] = []
        self.visual_metrics["Training accuracy"] = []
        self.visual_metrics["Validation loss"] = []
        self.visual_metrics["Validation precision"] = []
        self.visual_metrics["Validation accuracy"] = []
        if self.log_LR: self.visual_metrics["Learning rate"] = []

        self.save_hyperparameters()


    def forward(self, x, x_add=None, batch_idx=None):
        if x_add == None: 
            x, x_add, label = x

        # Generate the mask for the flattened sequence
        #sequence_length = x.size(0)
        #mask = self.generate_square_subsequent_mask(sequence_length).to(x.device)

        #print(f"Batch {batch_idx} Shape: " + str(x.shape) + " and " + str(x_add.shape))

        x = self.time2vec(x)
        x_add = self.weather_embedding(x_add)
        x = x + x_add

        attention_mask = nn.Transformer.generate_square_subsequent_mask(x.shape[0 if self.attention_dim_first == True else 1])
        output = self.transformer(x, x, src_mask=attention_mask, tgt_mask=attention_mask, src_is_causal=True, tgt_is_causal=True)
        output = self.fc(output) 

        return output


    def training_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add, batch_idx)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (pred > 0.5).int() #.type(torch.IntTensor)

        filtered_binary_pred = binary_pred[mask]

        filtered_numpy_target = filtered_target.detach().cpu().numpy()
        filtered_numpy_binary_pred = filtered_binary_pred.detach().cpu().numpy()

        precision = precision_score(filtered_numpy_target, filtered_numpy_binary_pred, zero_division=0)
        accuracy = accuracy_score(filtered_numpy_target, filtered_numpy_binary_pred)
        
        self.log('train_loss', loss)
        self.log('train_precision', precision)
        self.log('train_accuracy', accuracy)

        self.visual_metrics["Training loss"].append(loss.item())
        self.visual_metrics["Training precision"].append(precision)
        self.visual_metrics["Training accuracy"].append(accuracy)

        scheduler = self.lr_schedulers()
        if self.log_LR and self.trainer: 
            self.visual_metrics["Learning rate"].append(self.trainer.optimizers[0].param_groups[0]["lr"] * self.graph_lr_multiplier)
        if self.use_LR_scheduler:
            scheduler.step()

        #print(f"TRAINING: Batch {batch_idx} Shape: " + str(x.shape) + " and " + str(x_add.shape))

        return loss


    def validation_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (pred > 0.5).int() #.type(torch.IntTensor)
        filtered_binary_pred = binary_pred[mask]
        
        filtered_numpy_target = filtered_target.detach().cpu().numpy()
        filtered_numpy_binary_pred = filtered_binary_pred.detach().cpu().numpy()

        precision = precision_score(filtered_numpy_target, filtered_numpy_binary_pred, zero_division=0)
        accuracy = accuracy_score(filtered_numpy_target, filtered_numpy_binary_pred)
        
        self.log('val_loss', loss)
        self.log('val_precision', precision)
        self.log('val_accuracy', accuracy)

        self.visual_metrics["Validation loss"].append(loss.item())
        self.visual_metrics["Validation precision"].append(precision)
        self.visual_metrics["Validation accuracy"].append(accuracy)

        return {'val_loss': loss}

    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.fixed_learning_rate)
        if self.use_LR_scheduler == True: 

            max_lr = self.LR_scheduler_max # default: 0.0007 # suggested by LR finder: 0.03, 0.015, 0.00007; suggested by "Attention is all you need": 0.0007; the original paper for the OneCycleLR called "Super convergence: [...]" suggests very high values up to 6, but that likely doesn't translate 1:1 into PyTorch implementation
            base_lr = self.LR_scheduler_min # default: 0.000000175 # suggested by "Attention is all you need": 0.000000175 
            last_lr = self.LR_scheduler_convergence # default: 0.00016 # suggested by "Attention is all you need": degressivly decreasing value, lower than max_lr. This value is arbitrarily sampled from the formula when assuming that the total training duration is roughly 20 times as long as the warmup phase
            batch_count_per_epoch = self.training_batches_per_epoch_external + 1
            div_factor = max_lr/base_lr
            max_div_factor = base_lr/last_lr
            increase_phase_percentage = min(0.05, 100/self.trainer.max_epochs) # increase for the first 100 epochs or for 5% of total training time
            lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=(self.trainer.max_epochs * batch_count_per_epoch), pct_start=increase_phase_percentage, div_factor=div_factor, final_div_factor=max_div_factor)
            self.graph_lr_multiplier = 1/max_lr
            return [optimizer], [lr_scheduler]
        else:
            self.graph_lr_multiplier = 1
            return optimizer
    
    #def generate_square_subsequent_mask(self, sz):
    #    mask = torch.triu(
    #        torch.ones(sz, sz).bool(), 
    #        diagonal=1
    #    )

    #    return mask
