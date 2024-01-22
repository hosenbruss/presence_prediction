import torch
import pytorch_lightning as pl
import torch.nn as nn
import math

from sklearn.metrics import precision_score, accuracy_score

from .internal.Time2Vec import Time2Vec
from .internal.model_util import model_util


class Transformer_V2_regressive(pl.LightningModule):
    def __init__(self, in_dim, weather_dim, input_dim_3, hidden_dim=10, training_mode="regressive", change_to_auto_regression=0.5, prediction_step_length=(0,26), prediction_total_length=3, pos_weight=1, use_optimizer="AdamW", optimizer_beta1=None, optimizer_beta2=None, weight_decay=None, fixed_learning_rate=0.001, log_LR=True, use_LR_scheduler=True, LR_scheduler_min=0.000000175, LR_scheduler_max=0.00007, LR_scheduler_convergence=0.000016, LR_increase_phase_percentage=0.05):
        super(Transformer_V2_regressive, self).__init__()
        self.time2vec = Time2Vec(in_dim, hidden_dim)
        #self.time2vec=time2vec.Model(activation="sin",hidden_dim=hidden_dim)
        self.transformer = nn.Transformer(hidden_dim * 2, 4, batch_first=True)
        self.weather_embedding = nn.Linear(weather_dim, hidden_dim*2)
        self.pos_weight = torch.tensor([pos_weight]).cuda() if torch.cuda.is_available() else torch.tensor([pos_weight])
        self.loss_fun = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.fc = nn.Linear(hidden_dim*2, 1)

        self.training_mode = training_mode                          # supports "one-shot", "regressive" and "auto-regressive"
        self.change_to_auto_regression = change_to_auto_regression  # change to auto regression after percentage of the training time has passed
        self.prediction_step_length = prediction_step_length
        self.prediction_total_length = prediction_total_length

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

        model_util.configure_logging(self, log_lr = self.log_LR)
        self.save_hyperparameters()


    def forward(self, x, x_add=None, batch_idx=None, mode="auto-regressive", gold_token_x=None, gold_token_x_add=None):
        if x_add == None: 
            x, x_add, label = x

        # TODO:
            # - Drop non-given values and (expand prediction window accordingly?)
        # TODO: Alternative approaches:
            # - Possibly always use empty tensor or week day tensor or similar for decoder output?
            # - Only use masked decoder and always only use last produced element as step output
            # - Use different types of inputs für decoder and encoder (e.g. only x for decoder, only x_add for encoder)
            # - Only one prediction per training step
            # - Standardize length of past? E.g. drop oldest part of the past after every prediction
            # - fully connected layer between iterations?

        #print(f"Original shape: {x.size()}")

        #print(x[-1])
        #indices = torch.nonzero(x)[-1][-1].item() # possibly use this to remove empty values at the end of the tensor, potentially by increasing prediction horizon or by reordering to this: [empty][past][prediction] 

        x = self.time2vec(x)
        x_add = self.weather_embedding(x_add)
        x = x + x_add                

        if mode == "regressive":
            if gold_token_x == None or gold_token_x_add == None: 
                raise ValueError("Can not perform regressive mode predictions without gold tokens being provided.")
            else:
                gold_token_x = self.time2vec(gold_token_x)
                gold_token_x_add = self.weather_embedding(gold_token_x_add)
                gold_token_x = gold_token_x + gold_token_x_add

                gold_token_x = gold_token_x.flatten(-3, -2)      


        prev_size = x.size()    # [batch, day, time, feature] or [day, time, feature] 
        prev_timeslot_count = prev_size[-2]
        prediction_horizon = self.prediction_total_length * prev_timeslot_count                                        # "intended days" x "hours in a day"
        prediction_step = self.prediction_step_length[0] * prev_timeslot_count + self.prediction_step_length[1]        # "intended days" x "hours in a day" + "intended hours"
        #print(f" SIZE BEFORE: {x.size()}")
        x = x.flatten(-3, -2)   # [batch, day x time, feature] or [day x time, feature]    

        #print(f"DIMS: input {x.size()}, gold tokens {gold_token_x.size() if gold_token_x != None else 'None'}")

        # generate next token regressively
        transformer_prediction = None
        if mode == "regressive" or mode == "auto-regressive":
            # past values; starts with given values and will be expanded progressively
            past = last_step_output = x[..., :-prediction_step:, :]
            # last step output will be used for decoder input
            last_step_output = x[..., -prediction_step:, :] # setting this once makes the transformer always use a decoder length of prediction_step
            # final output to be filled
            transformer_prediction = None #torch.empty([0] + x.size())
            #print(f" Starting past/step size: {past.size()}/{last_step_output.size()}")

            step_counter = 0
            for index in range(math.ceil(prediction_horizon / prediction_step)):
                # generate source mask
                src_mask = self.generate_custom_causal_mask(past.shape[-2], prediction_step, self.device) # TODO: Move this inside loop

                #src_mask = nn.Transformer.generate_square_subsequent_mask(past.shape[-2], self.device)
                #tgt_mask = nn.Transformer.generate_square_subsequent_mask(last_step_output.shape[-2], self.device)
                step_output = self.transformer(past, last_step_output, src_mask=src_mask, src_is_causal=True)
                #print(f"Step {index}: past {past.size()}")

                # update past to include last step
                if mode == "auto-regressive": 
                    past = torch.cat((past, step_output))
                    last_step_output = step_output
                elif mode == "regressive": 
                    last_step_output = gold_token_x[..., index*prediction_step:((index + 1) * prediction_step), :]
                    past = torch.cat((past, last_step_output))
                    
                # remember all results for output
                if transformer_prediction == None: transformer_prediction = step_output
                else: transformer_prediction = torch.cat((transformer_prediction, step_output), -2)

                step_counter += 1
            
            #print(f"Total step count: {step_counter}")
            #print(f"Total prediction: {transformer_prediction.size()}")
            # drop predictions that were created extra because the step size was not divisible by the prediction horizon
            transformer_prediction = transformer_prediction[..., :prediction_horizon, :]
            
        elif mode=="one-shot": # obsolete? prob. the same as prediction_step=precition_horizon
            # get future and past from given input (only sensical for training; prediction should always be regressive)
            past = x[0:-prediction_horizon]
            future = x[-(prediction_horizon + 1):]
            #attention_mask = nn.Transformer.generate_square_subsequent_mask(prediction_horizon, self.device) need different mask
            transformer_prediction = self.transformer(past, future, tgt_mask=attention_mask, tgt_is_causal=True) #unfinished
        else:
            raise ValueError("Mode string was not recognized.")
        


        #print(f"SIZE AFTER: {x.size()}")
        #print(f"SIZE MASK: {attention_mask.size()}")
        new_size = list(prev_size)
        new_size[-3] = -1 # day count to be set automatically, batches, timeslots and feature dim should be restored to original values
        output = transformer_prediction.view(new_size)

        #print(f"Final prediction size: {output.size()}")

        #print(f"SIZE LAST: {output.size()}")
        output = self.fc(output) 

        return output

    def training_step(self, batch, batch_idx):
        x, x_add, target = batch
        pred = self(
            x[..., :-self.prediction_total_length, :, :], 
            x_add[..., :-self.prediction_total_length, :, :], 
            batch_idx, 
            mode = self.training_mode, 
            gold_token_x = x[..., -self.prediction_total_length:, :, :], 
            gold_token_x_add = x_add[..., -self.prediction_total_length:, :, :]
        )

        target = target[..., -self.prediction_total_length:, :]
        mask = ~target.isnan()

        filtered_pred = pred.squeeze(len(pred.shape)-1)[mask]
        filtered_target = target[mask]

        loss = self.loss_fun(filtered_pred, filtered_target)

        binary_pred = (pred > 0.5).int() #.type(torch.IntTensor)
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

        binary_pred = (pred > 0.5).int() #.type(torch.IntTensor)
        filtered_binary_pred = binary_pred[mask]
        
        model_util.log(self, loss, filtered_binary_pred, filtered_target, "val")

        return {'val_loss': loss}

    # creates a mask like torch.triu, but allows steps larger than 1
    def generate_custom_causal_mask(self, size, step_size, device):
        step_size = 2
        size = 10
        mask = torch.full((size, size), float('-inf'), device=device)
        for index in range(1, size):
            rows = mask[(index-1)*step_size:index * step_size]
            rows[:, :index * step_size] = 0
            mask[(index-1)*step_size:index * step_size] = rows
        
        return mask


    
    def configure_optimizers(self):
        # Transformer test notes:
        # LR_scheduler_max default: 0.0007 # suggested by LR finder: 0.03, 0.015, 0.00007; suggested by "Attention is all you need": 0.0007; the original paper for the OneCycleLR called "Super convergence: [...]" suggests very high values up to 6, but that likely doesn't translate 1:1 into PyTorch implementation
        # LR_scheduler_min default: 0.000000175 # suggested by "Attention is all you need": 0.000000175 
        # LR_scheduler_convergence default: 0.00016 # suggested by "Attention is all you need": degressivly decreasing value, lower than max_lr. This value is arbitrarily sampled from the formula when assuming that the total training duration is roughly 20 times as long as the warmup phase
        
        return model_util.configure_optimizers(self, self.use_optimizer, (self.optimizer_beta1, self.optimizer_beta2), self.weight_decay, self.use_LR_scheduler, self.LR_increase_phase_percentage, self.LR_scheduler_min, self.LR_scheduler_max, self.LR_scheduler_convergence, self.fixed_learning_rate)
