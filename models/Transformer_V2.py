import torch
import pytorch_lightning as pl

import torch.nn as nn
from sklearn.metrics import precision_score, accuracy_score

from .internal.Time2Vec import Time2Vec

class Transformer_V2(pl.LightningModule):
    def __init__(self, in_dim, weather_dim, input_dim_3, hidden_dim=10, window_size=1, pos_weight=4):
        super(Transformer_V2, self).__init__()
        self.time2vec = Time2Vec(in_dim, hidden_dim)
        #self.time2vec=time2vec.Model(activation="sin",hidden_dim=hidden_dim)
        self.transformer = nn.Transformer(hidden_dim * 2, 4) # TODO Batch_first
        self.weather_embedding = nn.Linear(weather_dim, hidden_dim*2)
        self.pos_weight = torch.tensor([pos_weight]).cuda() if torch.cuda.is_available() else torch.tensor([pos_weight])
        self.loss_fun = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.fc = nn.Linear(hidden_dim*2, 1)

        self.visual_metrics = dict()
        self.visual_metrics["Training loss"] = []
        self.visual_metrics["Training precision"] = []
        self.visual_metrics["Training accuracy"] = []
        self.visual_metrics["Validation loss"] = []
        self.visual_metrics["Validation precision"] = []
        self.visual_metrics["Validation accuracy"] = []

        self.save_hyperparameters()


    def forward(self, x, x_add=None):
        if x_add == None: 
            x, x_add, label = x

        # Generate the mask for the flattened sequence
        #sequence_length = x.size(0)
        #mask = self.generate_square_subsequent_mask(sequence_length).to(x.device)

        x = self.time2vec(x)
        x_add = self.weather_embedding(x_add)
        x = x + x_add

        attention_mask = nn.Transformer.generate_square_subsequent_mask(x.shape[0])

        output = self.transformer(x, x, src_mask=attention_mask, tgt_mask=attention_mask, src_is_causal=True, tgt_is_causal=True)
        output = self.fc(output) 

        return output


    def training_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (pred > 0.5).type(torch.IntTensor) # TODO: replace with filtered_pred?
        filtered_binary_pred = binary_pred[mask]

        filtered_numpy_target = filtered_target.detach().cpu().numpy()
        filtered_numpy_binary_pred = filtered_binary_pred.detach().cpu().numpy()

        precision = precision_score(filtered_numpy_target, filtered_numpy_binary_pred, zero_division=0)
        accuracy = accuracy_score(filtered_target, filtered_numpy_binary_pred)
        
        self.log('train_loss', loss)
        self.log('train_precision', precision)
        self.log('train_accuracy', accuracy)

        self.visual_metrics["Training loss"].append(loss.item())
        self.visual_metrics["Training precision"].append(precision)
        self.visual_metrics["Training accuracy"].append(accuracy)

        return loss


    def validation_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (pred > 0.5).type(torch.IntTensor)    # TODO: replace with filtered_pred?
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
        return torch.optim.Adam(self.parameters())
    
    #def generate_square_subsequent_mask(self, sz):
    #    mask = torch.triu(
    #        torch.ones(sz, sz).bool(), 
    #        diagonal=1
    #    )

    #    return mask
