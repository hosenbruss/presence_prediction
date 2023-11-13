import torch
import pytorch_lightning as pl

from .internal.pew_lstm_ts import Pew_LSTM_TS
from sklearn.metrics import precision_score, accuracy_score


# Expects data of type (input, input, label)
# Expects parameters of type (input, input)
class LSTM_V1_TS(pl.LightningModule):
    def __init__(self, in_dim, weather_dim, input_dim_3, hidden_dim=10, window_size=1, pos_weight=1):
        super(LSTM_V1_TS, self).__init__()
        self.lstm = Pew_LSTM_TS(in_dim=in_dim, hidden_dim=hidden_dim, weather_dim=weather_dim, window_size=window_size)
        self.pos_weight = torch.tensor([pos_weight]).cuda() if torch.cuda.is_available() else torch.tensor([pos_weight])
        self.loss_fun = torch.nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        
        self.visual_metrics = dict()
        self.visual_metrics["Training loss"] = []
        self.visual_metrics["Training precision"] = []
        self.visual_metrics["Training accuracy"] = []
        self.visual_metrics["Validation loss"] = []
        self.visual_metrics["Validation precision"] = []
        self.visual_metrics["Validation accuracy"] = []
        
        print(f"INITIALIZED WITH PARAMS {in_dim}, {weather_dim}")

        self.save_hyperparameters() 


    def forward(self, x, x_add=None):
        if x_add == None: 
            x, x_add, label = x
        return self.lstm(x, x_add)

    def training_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()
        
        filtered_pred = pred[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)
        
        binary_pred = (pred > 0.5).type(torch.IntTensor)    # TODO: replace with filtered_pred?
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

        return loss

    def configure_optimizers(self, my_optimizer = None):
        optimizer = None
        if my_optimizer != None:
            optimizer = my_optimizer
        else:
            optimizer = torch.optim.Adam(self.parameters())
        return optimizer

    def validation_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)

        mask = ~target.isnan()

        filtered_pred = pred[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)
        
        binary_pred = (pred > 0.5).type(torch.IntTensor)    # TODO: replace with filtered_pred?
        filtered_binary_pred = binary_pred[mask]
        
        filtered_numpy_target = filtered_target.detach().cpu().numpy()
        filtered_numpy_binary_pred = filtered_binary_pred.detach().cpu().numpy()

        precision = precision_score(filtered_numpy_target, filtered_numpy_binary_pred, zero_division=0)
        accuracy = accuracy_score(filtered_numpy_target, filtered_numpy_binary_pred)
        
        self.log('val_loss', loss.item())
        self.log('val_precision', precision)
        self.log('val_accuracy', accuracy)

        self.visual_metrics["Validation loss"].append(loss.item())
        self.visual_metrics["Validation precision"].append(precision)
        self.visual_metrics["Validation accuracy"].append(accuracy)

        return {'val_loss': loss}

        # TODO: RETURN VALUE? https://lightning.ai/docs/pytorch/stable/common/lightning_module.html

    #def on_validation_epoch_end(self):
    #    super().on_validation_epoch_end()
    #    print("")
    #    print("")
    #    print(self.validation_step_outputs[-1])
    #    print("")
        

    #def on_train_epoch_end(self) -> None:
    #    super().on_train_epoch_end()
    #    print("")
    #    print("")
    #    print(self.train_step_outputs[-1])
    #    print("")