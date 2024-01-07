import torch
import pytorch_lightning as pl

from sklearn.metrics import precision_score, accuracy_score
from helpers.profiling.time_profiling import TimeProfiler

class model_util:
    batch_count_per_epoch = None    # must be set externally to determine LR curve. If this is not set but a LR scheduler is used that requires this, an error is raised.

    log_per_epoch = True            # wether logs are averaged per epoch. Lightning requires this to be True if checkpoints should represent the best result per Epoch.

    @staticmethod
    def configure_logging(model: pl.LightningModule, log_lr=False, use_val_loop=None, use_testing_loop=None, use_prediction_loop=None):
        model.visual_metrics = dict()
        model.visual_metrics["Training loss"] = []
        model.visual_metrics["Training precision"] = []
        model.visual_metrics["Training accuracy"] = []
        if log_lr: 
            model.visual_metrics["Learning rate"] = []
            model.graph_lr_multiplier = 1

        if use_val_loop: model_util.enable_loop("val")
        if use_testing_loop: model_util.enable_loop("test")
        if use_prediction_loop: model_util.enable_loop("pred")


    @staticmethod
    def log(model: pl.LightningModule, loss, binary_pred=None, binary_target=None, metric_type="train"):
        full_metric_string = model_util._get_loop_type(metric_type)

        filtered_numpy_target = binary_target.detach().cpu().numpy()
        filtered_numpy_binary_pred = binary_pred.detach().cpu().numpy()

        precision = precision_score(filtered_numpy_target, filtered_numpy_binary_pred, zero_division=0)
        accuracy = accuracy_score(filtered_numpy_target, filtered_numpy_binary_pred)

        model.log(f'{metric_type}_loss', loss, on_epoch=model_util.log_per_epoch)
        model.log(f'{metric_type}_precision', precision, on_epoch=model_util.log_per_epoch)
        model.log(f'{metric_type}_accuracy', accuracy, on_epoch=model_util.log_per_epoch)

        model.visual_metrics[f"{full_metric_string} loss"].append(loss.item())
        model.visual_metrics[f"{full_metric_string} precision"].append(precision)
        model.visual_metrics[f"{full_metric_string} accuracy"].append(accuracy)

        #print(f"{full_metric_string} Batch {batch_idx} Shape: " + str(x.shape) + " and " + str(x_add.shape))


    @staticmethod
    def configure_optimizers(model: pl.LightningModule, use_optimizer, betas=None, weight_decay=None, use_LR_scheduler=False, LR_increase_phase_percentage=None, LR_scheduler_min=None, LR_scheduler_max=None, LR_scheduler_convergence=None, fixed_learning_rate=None):
        optimizer_params = {"params": model.parameters()}
        if use_LR_scheduler == False and fixed_learning_rate != None: optimizer_params["lr"] = fixed_learning_rate
        if betas != None and type(betas) == list and betas[0] != None and betas[1] != None: optimizer_params["betas"] = fixed_learning_rate
        if weight_decay != None: optimizer_params["weight_decay"] = weight_decay

        optimizer = None
        if use_optimizer == "SGD": optimizer = torch.optim.SGD(**optimizer_params)
        elif use_optimizer == "AdamW": optimizer = torch.optim.AdamW(**optimizer_params)
        elif use_optimizer == "Adamax": optimizer = torch.optim.Adamax(**optimizer_params)
        elif use_optimizer == "Adam": optimizer = torch.optim.Adam(**optimizer_params)
        else: raise ValueError("Model used invalid optimizer string.")

        scheduler_fully_defined = (LR_increase_phase_percentage != None and LR_scheduler_min != None and LR_scheduler_max != None and LR_scheduler_convergence != None)
        scheduler_partly_defined = (LR_increase_phase_percentage != None or LR_scheduler_min != None or LR_scheduler_max != None or LR_scheduler_convergence != None)
        if use_LR_scheduler == True and scheduler_fully_defined == False: raise ValueError("Model wants to use LR scheduler, but does not define all neccessary params.")
        elif use_LR_scheduler == False and scheduler_partly_defined == True: raise ValueError("Model defines LR scheduler params but does not use LR scheduler.")

        if model_util.batch_count_per_epoch == None and use_LR_scheduler: raise ValueError("The batch count per epoch has not been set. Some LR schedulers require this so deterime the LR curve.")

        if use_LR_scheduler == True: 
            max_lr = LR_scheduler_max 
            base_lr = LR_scheduler_min 
            last_lr = LR_scheduler_convergence 
            batch_count_per_epoch = model_util.batch_count_per_epoch + 1
            div_factor = max_lr/base_lr
            max_div_factor = base_lr/last_lr
            increase_phase_percentage = LR_increase_phase_percentage
            lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=(model.trainer.max_epochs * batch_count_per_epoch), pct_start=increase_phase_percentage, div_factor=div_factor, final_div_factor=max_div_factor)
            model.graph_lr_multiplier = 1/max_lr
            return [optimizer], [lr_scheduler]
        else:
            model.graph_lr_multiplier = 1
            return optimizer

    @staticmethod
    def batch_step(model: pl.LightningModule, log_LR, use_LR_scheduler):
        if log_LR and model.trainer: 
            model.visual_metrics["Learning rate"].append(model.trainer.optimizers[0].param_groups[0]["lr"] * model.graph_lr_multiplier)
        if use_LR_scheduler:
            model.lr_schedulers().step()

    @staticmethod
    def enable_loop(model, loop_string):
        full_metric_string = model_util._get_loop_type(loop_string)

        model.visual_metrics[f"{full_metric_string} loss"] = []
        model.visual_metrics[f"{full_metric_string} precision"] = []
        model.visual_metrics[f"{full_metric_string} accuracy"] = []

    @staticmethod
    def set_batch_count(batch_count):
        model_util.batch_count_per_epoch = batch_count

    @staticmethod
    def _get_loop_type(type_string):
        full_metric_string = ""
        if type_string == "train": full_metric_string = "Training"
        elif type_string == "val": full_metric_string = "Validation"
        elif type_string == "test": full_metric_string = "Testing"
        elif type_string == "predict": full_metric_string = "Prediction"
        else: raise ValueError("Model used invalid metric type for logging.")

        return full_metric_string
    

        
    