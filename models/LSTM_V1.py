import torch
import pytorch_lightning as pl

from .internal.pew_lstm import Pew_LSTM


# Expects data of type (input, input, label)
# Expects parameters of type (input, input)
class LSTM_V1(pl.LightningModule):
    def __init__(self, in_dim, weather_dim, input_dim_3, hidden_dim=10, window_size=1):
        super(LSTM_V1, self).__init__()
        self.lstm = Pew_LSTM(in_dim=in_dim, hidden_dim=hidden_dim, weather_dim=weather_dim, window_size=window_size)
        self.pos_weight = torch.tensor([2/10]).cuda() if torch.cuda.is_available() else torch.tensor([2/10])
        self.loss_fun = torch.nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.validation_step_outputs = []
        self.train_step_outputs = []
        self.train_losses = []
        self.val_losses = []

        self.train_accuracies = []
        self.train_precisions = []
        self.val_accuracies = []
        self.val_precisions = []
        
        self.visual_metrics = dict()
        self.visual_metrics["Training loss"] = []
        self.visual_metrics["Validation loss"] = []

        self.save_hyperparameters() #untested


    def forward(self, x, x_add):
        return self.lstm(x, x_add)

    def training_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)
        loss = self.loss_fun(pred[~target.isnan()], target[~target.isnan()])
        self.train_step_outputs.append(loss)
        self.log('train_loss', loss)
        self.train_losses.append(loss.item())

        #if len(self.visual_metrics["Training loss"]) < (self.current_epoch + 1): 
        #    self.visual_metrics["Training loss"].append(loss.item())
        #else:
        #    self.visual_metrics["Training loss"][self.current_epoch] += loss.item() / self.step

        self.visual_metrics["Training loss"].append(loss.item())

        #binary_pred = (pred > 0.5).type(torch.IntTensor)
        #precision = precision_score(target[~target.isnan()].detach().cpu().numpy(),
                                    #binary_pred[~target.isnan()].detach().cpu().numpy())
        #accuracy = accuracy_score(target[~target.isnan()].detach().cpu().numpy(), binary_pred[~target.isnan()].detach().cpu().numpy())
        #self.log('train_precision', precision)
        #self.log('train_accuracy', accuracy)
        #self.train_accuracies.append(accuracy)
        #self.train_precisions.append(precision)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters())
        return optimizer

    def validation_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(x, x_add)
        loss = self.loss_fun(pred[~target.isnan()], target[~target.isnan()])
        self.validation_step_outputs.append(loss)
        self.log('val_loss', loss)
        self.val_losses.append(loss.item())

        self.visual_metrics["Validation loss"].append(loss.item())

        #binary_pred = (pred > 0.5).type(torch.IntTensor).cuda()
        #target = target.cuda()
        #precision = precision_score(target[~target.isnan()].detach().cpu().numpy(),
                                    #binary_pred[~target.isnan()].detach().cpu().numpy())
        #precision = precision_score(target[~target.isnan()].detach(),
            #binary_pred[~target.isnan()].detach())
        #accuracy = accuracy_score(target[~target.isnan()], binary_pred[~target.isnan()])
        #self.log('val_precision', precision)
        #self.log('val_accuracy', accuracy)
        #self.val_accuracies.append(accuracy)
        #self.val_precisions.append(precision)
        return {'val_loss': loss}

        # TODO: PB: RETURN VALUE? https://lightning.ai/docs/pytorch/stable/common/lightning_module.html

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