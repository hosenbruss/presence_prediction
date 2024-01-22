import argparse
import importlib
import os
import warnings
import torch
import pandas as pd
import pytorch_lightning as pl
import numpy as np
import math
import itertools
import inspect
import numbers

from datetime import date, timedelta
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from tqdm import tqdm 
from pytorch_lightning.utilities.combined_loader import CombinedLoader
from pytorch_lightning.tuner import Tuner
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from sklearn.metrics import precision_score, accuracy_score

import helpers.logging 
from data.internal.data_processing import data_processing_util
from models.internal.model_util import model_util


class presence_prediction:
    # command line arguments
    default_model_file = "LSTM_V1_longmem"          # python file within the 'models' directory, containing a lightning module.
    default_data_procurer_file = "dynamic_multiuser"# python file within the 'data' directory, containing a data_procurer.
    default_data_from_storage = False               # wether data should be retrieved from local storage if available.
    default_data_to_storage = False                 # wether data should be saved to local storage.
    default_data_to_readable_file = False           # wether data should be saved in a readable format in addition to the local storage format. Independent from local storage. 
    default_data_storage_file = "auto"              # local data storage name. If "auto" is given, it will automatically be resolved using datestrings.
    default_logging_mode = "CONSOLE"                # defines the amount of logging. 'Full' generates text log files and images. 'Console' generates no files. 
    default_worker_count = 0                        # defines how many threads are used for the data loaders.
    default_epochs = 12                             # defines for how many epochs the training should last.
    default_accelerator = "auto"                    # defines which type of processor is used (GPU or CPU)
    default_batch_size = 32                         
    default_sequence_length = 32
    default_extrapolation = "now"
    default_data_time_shift = None
    default_drop_last = True                        # make sure batches are of equal size by dropping the oldest data
    default_multi_dataloader = False                # use multiple dataloaders. Is required to separate datasets from multiple users if 'drop last' is not enabled.
    default_find_learning_rate = False              # attempt to dynamically find an optimal fixed learning rate.

    # developer settings
    live_show_graph = True
    live_save_graph = True
    plot_learning_rate = True
    test_mode = True
    log_timings = False
    deterministic = True


    def __init__(self, model_file=None, data_procurer_file=None, data_time_shift=None, data_from_storage=None, data_to_storage=None, data_storage_filename=None, data_to_readable_file=None, batch_size=None, sequence_length=None, drop_last=None, multi_dataloader=None, find_learning_rate=None, version=None, logging_mode=None, user=None, household=None, date=None, days=None, extrapolation="now", split=None, epochs=None, accelerator=None, workers=None):
        # prepare all params
        if data_from_storage == True and data_to_storage is None: 
            self.data_to_storage = False
            self.data_from_storage = True
        if data_to_storage == True and data_from_storage is None:
            self.data_to_storage = True
            self.data_from_storage = False
        else:
            self.data_from_storage = data_from_storage if data_from_storage is not None else self.default_data_from_storage #(False if data_to_storage == True else presence_prediction.default_data_from_storage)
            self.data_to_storage = data_to_storage if data_to_storage is not None else self.default_data_to_storage #(False if data_from_storage == True else presence_prediction.default_data_to_storage)

        self.data_procurer_file = data_procurer_file if data_procurer_file is not None else self.default_data_procurer_file
        self.model_file = model_file if model_file is not None else self.default_model_file
        self.batch_size = batch_size if batch_size is not None else self.default_batch_size
        self.sequence_length = self.batch_size #sequence_length if sequence_length is not None else self.default_sequence_length
        self.data_time_shift = data_time_shift if data_time_shift is not None else self.default_data_time_shift
        self.epochs = epochs if epochs is not None else self.default_epochs
        self.drop_last = drop_last if drop_last is not None else self.default_drop_last 
        self.multi_dataloader = multi_dataloader if multi_dataloader is not None else self.default_multi_dataloader 
        self.find_learning_rate = find_learning_rate if find_learning_rate is not None else self.default_find_learning_rate
        self.data_to_readable_file = data_to_readable_file if data_to_readable_file is not None else self.default_data_to_readable_file
        self.data_storage_file = data_storage_filename if data_storage_filename is not None else self.default_data_storage_file
        self.logging_mode = logging_mode if logging_mode is not None else self.default_logging_mode
        self.log_base_directory = os.path.join("training_results", self.model_file)
        self.workers = workers if workers is not None else self.default_worker_count
        self.accelerator = accelerator if accelerator is not None else self.default_accelerator
        self.extrapolation = extrapolation if extrapolation is not None else self.default_extrapolation
        self.date = date
        self.days = days
        self.user = user
        self.split = split
        self.version = version
        self.datasets = None
        

        data_processing_util.test_mode = self.test_mode
        self.lightning_profiler_mode = "simple" if self.log_timings else None

        # initialize logger
        self.logger = helpers.logging.logger(self.logging_mode, use_time_profiler=self.log_timings)

        # set up checkpoints
        tl_checkpoint_callback = ModelCheckpoint(
            filename="{epoch:0>7}-best_loss_ckpt-{train_loss:.2f}",
            every_n_epochs=1,
            monitor='train_loss', 
            mode='min'
        ) 
        ta_checkpoint_callback = ModelCheckpoint(
            filename="{epoch:0>7}-best_acc_ckpt-{train_accuracy:.2f}",
            every_n_epochs=1,
            monitor='train_accuracy', 
            mode='max'
        ) 
        tp_checkpoint_callback = ModelCheckpoint(
            filename="{epoch:0>7}-best_prec_ckpt-{train_precision:.2f}",
            every_n_epochs=1,
            monitor='train_precision', 
            mode='max'
        ) 
        last_checkpoint_callback = ModelCheckpoint(
            filename="conclusion-{epoch:0>7}",
            every_n_epochs=1,
            monitor=None
        ) 

        # ensure reproducability of results
        if self.deterministic == True: pl.seed_everything(2, workers=True)

        # set up logging for LR
        lr_monitor = LearningRateMonitor(logging_interval='step')

        # initialize trainer (done early for logging and device selection)
        if not os.path.exists(self.log_base_directory): os.makedirs(self.log_base_directory)
        self.trainer = pl.Trainer(profiler=self.lightning_profiler_mode, enable_progress_bar=True, deterministic=self.deterministic, max_epochs=self.epochs + 1, log_every_n_steps=1, accelerator=self.accelerator, devices="auto", default_root_dir=self.log_base_directory, callbacks=[tl_checkpoint_callback, ta_checkpoint_callback, tp_checkpoint_callback, last_checkpoint_callback, self.logger, lr_monitor], logger=CSVLogger(save_dir=self.log_base_directory), num_sanity_val_steps=-1)
        self.log_directory = self.trainer.logger.log_dir
        self.logger.set_experiment_info(self.log_directory, self.trainer.logger.version, self.model_file, self.data_procurer_file, self.data_from_storage)
        
        # determine used accelerator
        self.used_accelerator = str(type(self.trainer.accelerator).__name__)
        if "cuda" in self.used_accelerator.lower():
            self.used_precision = "medium"
        else:
            self.used_precision = "highest"
        torch.set_float32_matmul_precision(self.used_precision) # torch recommends this

        # log all given information
        self.logger.headline("Initializing new presence prediction")
        self.logger.info("Used options for presence predition: ")
        self.logger.info(f"File for (lightning) model definition: '{self.model_file}'" + (" was given. " if model_file is not None else " was used by default."))
        self.logger.info(f"File for data procurement: '{self.data_procurer_file}'" + (" was given. " if data_procurer_file is not None else " was used by default."))
        self.logger.info(f"User parameter for data procurement: '{self.user}'" + (" was given. " if user is not None else " was used by default."))
        self.logger.info(f"Date parameter for data procurement: '{self.date}'" + (" was given. " if date is not None else " was used by default."))
        self.logger.info(f"Days parameter for data procurement: '{self.days}'" + (" was given. " if days is not None else " was used by default."))
        self.logger.info(f"Extrapolate parameter for data procurement: '{self.extrapolation}'" + (" was given. " if extrapolation is not None else " was used by default."))
        self.logger.info(f"Split parameter for data procurement: '{self.split}'" + (" was given. " if split is not None else " was used by default."))
        self.logger.info(f"Batch size: '{self.batch_size}'" + (" was given. " if batch_size is not None else " was used by default."))
        self.logger.info(f"Sequence length: '{self.sequence_length}'" + (" was given. " if sequence_length is not None else " was used by default."))
        self.logger.info(f"Time shift: '{self.data_time_shift}'" + (" was given. " if data_time_shift is not None else " was used by default."))
        self.logger.info(f"Drop last batch if incomplete: '{self.drop_last}'" + (" was given. " if drop_last is not None else " was used by default."))
        self.logger.info(f"Use multiple DataLoaders: '{self.multi_dataloader}'" + (" was given. " if multi_dataloader is not None else " was used by default."))
        self.logger.info(f"Gathering data locally: '{self.data_from_storage}'" + (" was given. " if data_from_storage is not None else " was used by default."))
        self.logger.info(f"Storing data locally: '{self.data_to_storage}'" + (" was given. " if data_to_storage is not None else " was used by default."))
        self.logger.info(f"Local data storage file: '{self.data_storage_file}'" + (" was given. " if data_storage_filename is not None else " was used by default."))
        self.logger.info(f"Storing data in readable format: '{self.data_to_readable_file}'" + (" was given. " if data_to_readable_file is not None else " was used by default."))
        self.logger.info(f"Logging mode: '{self.logging_mode}'" + (" was given. " if logging_mode is not None else " was used by default."))
        self.logger.info(f"Amount of workers for DL: '{self.default_worker_count}'" + (" was given. " if workers is not None else " was used by default."))
        self.logger.info(f"Given accelerator: '{self.accelerator}'" + (" was given. " if accelerator is not None else " was used by default."))
        self.logger.info(f"Used accelerator: '{self.used_accelerator}'" + (" determined automatically."))
        self.logger.info(f"Used precision: '{self.used_precision}'" + (" was determined based on the used accelerator. The setting 'medium' is recommended for CUDA-based accelerators."))
        self.logger.info(f"Find learning rate dynamically: '{self.find_learning_rate}'" + (" was given. " if find_learning_rate is not None else " was used by default."))
        self.logger.info(f"Number of epochs for training: '{self.epochs}'" + (" was given. " if epochs is not None else " was used by default."))
        self.logger.info(f"Version: '{self.version}'" + (" was given. " if version is not None else " was given, starting with fresh model."))


        # initialize data procurer
        self.logger.headline(f"Loading data procurer '{self.data_procurer_file}'")
        self.data_procurer_name = self.data_procurer_file
        self.data_procurer_subclass = getattr(importlib.import_module("data." + self.data_procurer_file), self.data_procurer_name) # TODO: do additional sanity checks (e.g. see if file is there and maybe in correct directory)
        self.data_procurer = self.data_procurer_subclass(
            logger = self.logger,
            from_storage = self.data_from_storage,
            to_storage = self.data_to_storage,
            storage_file = self.data_storage_file,
            store_readable = self.data_to_readable_file
        ) 
        self.logger.info(f"Data procurer {self.data_procurer.__class__.__name__} loaded succesfully.")

        # load data
        self.datasets = self.data_procurer.load(self.data_time_shift, date=self.date, days=self.days, user=self.user, split=self.split, extra=self.data_time_shift, extrapolate=self.extrapolation)


        # initialize model class
        self.logger.headline(f"Loading model {self.model_file}")
        self.model_name = self.model_file
        self.model_module_class = getattr(importlib.import_module("models." + self.model_file), self.model_name)

        # initialize fresh model
        if self.version == None:
            self.model = self.model_module_class(
                self.datasets[0][0].tensors[0].shape[-1],
                self.datasets[0][0].tensors[1].shape[-1] if len(self.datasets[0][0].tensors) > 2 else None, # 2 input, 1 label
                self.datasets[0][0].tensors[2].shape[-1] if len(self.datasets[0][0].tensors) > 3 else None # 3 input, 1 label
            )
            self.logger.info(f"Model {self.model.__class__.__name__} loaded successfully.")
        # load model from checkpoint
        elif self.version != None:
            self.version_directory_path = os.path.join("training_results", self.model_file, "lightning_logs", "version_" + self.version, "checkpoints") # potentially replace this with more adjustable path
            
            all_ckpt_files = [filename for filename in os.listdir(self.version_directory_path) if filename.endswith(".ckpt")]
            all_ckpt_files.sort()
            
            if len(all_ckpt_files) <= 0:
                raise ValueError(f"No trained model could be found at: {self.version_directory_path}.")
            
            found_filename = all_ckpt_files[-1]
            self.full_ckpt_path = os.path.join(self.version_directory_path, found_filename)
            self.logger.info(f"Loading from version {self.version}, checkpoint '{found_filename}'.")

            # load previously trained state for the model
            self.model = self.model_module_class.load_from_checkpoint(self.full_ckpt_path) # may be adjust to fit differently shaped data by first inspecting the dataset and then passing params, e.g. in_dim=128, out_dim=10
            self.model_stats = torch.load(self.full_ckpt_path)
            self.logger.set_starting_epoch(self.model_stats['epoch'])
            self.logger.info(f"Model loaded from {self.model_stats['epoch']} epochs of training.")
        else:
            self.logger.info("No trained version of the model was given.")

        # TODO: add sanity check to see if self.days and model.trained_shift or model.supports_regression fit

        # ignore known warnings
        warnings.filterwarnings("ignore", ".*does not have many workers.*")
        warnings.filterwarnings("ignore", ".*Experiment logs directory.*")
        warnings.filterwarnings("ignore", ".*You defined a `validation_step` but have no `val_dataloader`.*")
        

    """Performs the model training based on the initially given parameters."""
    def train(self):
        self.logger.headline("Starting Training")
        self.logger.info(f"Storing results in version {self.trainer.logger.version}.")
        self.logger.info(f"Training on {len(self.datasets)} users.")
        self.logger.info(f"Potentially dropping oldest samples: {str(self.drop_last)}")
        self.logger.info(f"Using multiple DataLoaders: {self.multi_dataloader}")

        # sanity check for data settings
        if self.multi_dataloader == True and self.default_drop_last == True:
            self.logger.info("Using multiple DataLoaders and dropping data when the amount of data is not divisable by the batch size. Using both of these options together is redundant.")
        elif self.multi_dataloader == False and self.drop_last == False:
            self.logger.critical("Warning: Multi Dataloaders are disabled and incomplete batches will not be dropped. This will lead to intermixed datasets if multiple datasets are provided. This should not be used for multi-user training.")
        if self.extrapolation != "none":
            self.logger.critical("Warning: Using data extrapolation up to current datetime for training purposes. This may heavily alter training data if users are present whose data is significantly older.") 

        train_datasets = []
        val_datasets = []

        train_dataloaders = []
        val_dataloaders = []

        train_batch_count = 0
        val_batch_count = 0

        train_average_dataset_metrics = dict()
        val_average_dataset_metrics = dict()

        # prepare data to be passed to the model appropriately
        for user_index in range(len(self.datasets)):
            for dataset_type in range(len(self.datasets[user_index])):
                if self.datasets[user_index][dataset_type] == None: continue
                set_name = "Training" if dataset_type == 0 else "Validation" 

                # remove oldest samples to ensure batches all have equal size
                extra_samples = len(self.datasets[user_index][dataset_type]) % self.batch_size
                new_len = None
                if self.drop_last == True: 
                    if extra_samples > 0: 
                        self.datasets[user_index][dataset_type].tensors = tuple(subtensor[extra_samples:] for subtensor in self.datasets[user_index][dataset_type].tensors)
                        new_len = len(self.datasets[user_index][dataset_type])
                        
                if new_len == 0:   
                    self.logger.info(f"{set_name} set for user {user_index} has been dropped completely as it had an insufficient amount of samples.", True) 
                    continue

                # output training data stats
                dataset_metrics = data_processing_util.generate_dataset_metrics(self.datasets[user_index][dataset_type])
                self.logger.info(f"{set_name} set metrics for user {user_index}:", True) 
                self.logger.info(f"- {dataset_metrics['samples']} samples with batch size of {self.batch_size}.") 
                self.logger.info(f"- {round((dataset_metrics['labeled_count']/dataset_metrics['total_label_fields_count']) * 100)}% of all data is labeled with {dataset_metrics['labeled_count']} labels.")
                self.logger.info(f"- {round((dataset_metrics['positive_count']/dataset_metrics['labeled_count']) * 100)}% of labeled data has label 1.")
                self.logger.info(f"- {extra_samples} extra samples {'have been dropped' if self.drop_last else 'make up an irregularily sized batch'} as the sample count is not divisible by batch size.")

                dataset_batch_count = math.ceil(len(self.datasets[user_index][dataset_type])/self.batch_size)

                if dataset_type == 0: 
                    train_batch_count += dataset_batch_count
                    train_datasets.append(self.datasets[user_index][dataset_type])
                    if self.multi_dataloader == True: train_dataloaders.append(DataLoader(self.datasets[user_index][dataset_type], batch_size=self.batch_size, shuffle=False, num_workers=self.workers))
            
                    for metric in dataset_metrics: 
                        if isinstance(dataset_metrics[metric], numbers.Number): train_average_dataset_metrics[metric] = (dataset_metrics[metric] * dataset_batch_count) + train_average_dataset_metrics.get(metric, 0)
                elif dataset_type == 1: 
                    val_batch_count += dataset_batch_count
                    val_datasets.append(self.datasets[user_index][dataset_type])
                    if self.multi_dataloader == True: val_dataloaders.append(DataLoader(self.datasets[user_index][dataset_type], batch_size=self.batch_size, shuffle=False, num_workers=self.workers))

                    for metric in dataset_metrics:  
                        if isinstance(dataset_metrics[metric], numbers.Number): val_average_dataset_metrics[metric] = (dataset_metrics[metric] * dataset_batch_count) + val_average_dataset_metrics.get(metric, 0)

            if len(self.datasets[user_index]) < 2 or self.datasets[user_index][1] == None: self.logger.info(f"No validation data set has been provided for user {user_index}.") 

        # get dataset metric averages across all users
        for metric in train_average_dataset_metrics:
            train_average_dataset_metrics[metric] = train_average_dataset_metrics[metric] / train_batch_count
        for metric in val_average_dataset_metrics:
            val_average_dataset_metrics[metric] = val_average_dataset_metrics[metric] / val_batch_count

        self.logger.info(f"Average training set metrics across all users:", True) 
        self.logger.info(f"- {train_average_dataset_metrics['samples']} samples per user with batch size of {self.batch_size}.") 
        self.logger.info(f"- {round((train_average_dataset_metrics['labeled_count']/train_average_dataset_metrics['total_label_fields_count']) * 100)}% of all data is labeled with {train_average_dataset_metrics['labeled_count']} labels.")
        self.logger.info(f"- {round((train_average_dataset_metrics['positive_count']/train_average_dataset_metrics['labeled_count']) * 100)}% of labeled data has label 1.")

        if len(val_datasets) > 0:
            self.logger.info(f"Average validation set metrics across all users:", True) 
            self.logger.info(f"- {val_average_dataset_metrics['samples']} samples per user with batch size of {self.batch_size}.") 
            self.logger.info(f"- {round((val_average_dataset_metrics['labeled_count']/val_average_dataset_metrics['total_label_fields_count']) * 100)}% of all data is labeled with {val_average_dataset_metrics['labeled_count']} labels.")
            self.logger.info(f"- {round((val_average_dataset_metrics['positive_count']/val_average_dataset_metrics['labeled_count']) * 100)}% of labeled data has label 1.")

        # create data loaders
        if self.multi_dataloader == True:
            train_dataloaders.append([0])  # workaround for lightning. Creates a placeholder element in the infinite iteration cycle of dataloaders since lightning apparently iterates an additional time at the end of every epoch. Only seems to apply to the training loop.
            self.train_dataloader = itertools.cycle(itertools.chain(*train_dataloaders)) # this workaround is required until lightning implements support for sequential loading within CombinedDataLoaders
            self.val_dataloader = None
            if len(val_datasets) > 0: self.val_dataloader = itertools.cycle(itertools.chain(*val_dataloaders)) 
        else:
            self.train_dataloader = DataLoader(ConcatDataset(train_datasets), batch_size=self.batch_size, shuffle=False, num_workers=self.workers)
            self.val_dataloader = None
            if len(val_datasets) > 0: self.val_dataloader = DataLoader(ConcatDataset(val_datasets), batch_size=self.batch_size, shuffle=False, num_workers=self.workers)

        # Configure trainer to handle correct amount of batches per epoch. Every unique batch should be handled once per epoch.
        if self.multi_dataloader == True: 
            if val_batch_count == 1 or train_batch_count == 1: raise ValueError("Having only exactly one batch is not supported by Lightning when using multiple DataLoaders.")
            self.trainer.limit_train_batches = train_batch_count
            if val_batch_count > 0: self.trainer.limit_val_batches = val_batch_count
        if val_batch_count > 0: model_util.enable_loop(self.model, "val")        
        model_util.set_batch_count(train_batch_count)
        self.logger.info(f"Training on {train_batch_count} unique batches per epoch.", True)
        self.logger.info(f"Validating on {val_batch_count} unique batches per epoch.")

        # find appropriate learning rate dynamically
        if self.find_learning_rate:
            self.logger.info("Trying to find learning rate dynamically.")
            if "fixed_learning_rate" not in inspect.signature(self.model.__init__).parameters:
                self.logger.info("Model does not support dynamic initialization of learning rate.")
            else:
                tuner = Tuner(self.trainer)
                lr_finder = tuner.lr_find(self.model, train_dataloaders=self.train_dataloader, mode="exponential", num_training=500, attr_name="fixed_learning_rate")

                if self.plot_learning_rate:
                    fig = lr_finder.plot(suggest=True)
                    fig.show()

                new_lr = lr_finder.suggestion()
                self.logger.info(f"Using estimated optimal learning rate: {new_lr}.")
                self.model.hparams.lr = new_lr
                self.model.learning_rate = new_lr

                # reset visual metrics generated by lr_finder
                if hasattr(self.model, 'visual_metrics'):
                    for metric_key_a in self.model.visual_metrics: self.model.visual_metrics[metric_key_a] = []
                    for metric_key_b in self.logger.extra_sanity_data: self.logger.extra_sanity_data[metric_key_b] = []

        # automatically set pos_weights based on distribution of labels. This may speed up training significantly and may also improve final convergence in some cases.
        if hasattr(self.model, 'adjust_pos_weights') and callable(self.model.adjust_pos_weights):
            pos_fraction = train_average_dataset_metrics['positive_count']/train_average_dataset_metrics['labeled_count']
            neg_fraction = 1 - pos_fraction
            imbalance_ratio = abs((neg_fraction - 0.5) / 0.5)

            # This is a heuristic based on various test cases. More tests with different data may reveal more consise approaches.
            # Ensures that stronger imbalances are not fully compensated, as that may cause an increasingly unstable loss. Small imbalances are compensated almost completely.
            # Alternative viable approach might be to ensure that the label that has less representation is ensured to be be exactly at 0.33 representation after compensation.
            if neg_fraction >= pos_fraction: pos_weights = (neg_fraction/pos_fraction) * (1 - imbalance_ratio**2)
            if neg_fraction <= pos_fraction: pos_weights = (neg_fraction/pos_fraction) / (1 - imbalance_ratio**2)
            pos_weights = int(pos_weights * 100) / 100 # round down to 2 decimals by truncating
                                     
            self.model.adjust_pos_weights(pos_weights)
            self.logger.info(f"Weights for positive predictions have automatically been set to {pos_weights}.")
        else:
            hard_pos_weights = getattr(self.model, 'pos_weight', "Unkown")
            if hard_pos_weights != "Unkown": hard_pos_weights = hard_pos_weights.item()
            self.logger.info(f"Model does not support dynamic adjustment of label weights. Used weights: {hard_pos_weights}.")
            
        # Possible TODO:
            # - Add more batches with varying offset
            # - Add more batches with varying length or by patching
            # - Add multiple training steps (e.g. multiple prediction lengths or more importantly with and without regression)

        # start visual logging
        self.logger.start_auto_graph(self.model, self.epochs, None, self.live_show_graph, self.live_save_graph)

        # fit model
        self.trainer.fit(self.model, train_dataloaders=self.train_dataloader, val_dataloaders=self.val_dataloader)

        # save training results in pure torch format
        torch.save(self.model.state_dict(), os.path.join(self.log_directory, "checkpoints", "final_torch_states.pth"))
        torch.save(self.model.optimizers().optimizer.state_dict(), os.path.join(self.log_directory, "checkpoints", "final_torch_optimizer.pth"))

        self.logger.info(f"Training ended.")
        self.logger.show_graph_permanently()

        return self.logger.logging_directory


    def evaluate(self, window_size_step=4, window_offset_step=8, prediction_length_step=1, prediction_length_max=3, user_treshold=0.5, graph_types=(1,2,3), draw_vertical_contours=True, draw_horizontal_contours=False, use_colormap=True, save_video=True, save_image=True, show_live=True):
        """ 
        Evaluates a trained models performance by varying inputs across multiple dimensions while performing predicitons. Generates multiple 3D graphs to visualize the dependency of accuarcy and precision upon two input dimensions at a time.

        Args:
            window_size_step (int): 
                Desired increase in input sequence length between evaluation steps in days. Keeps increasing until the maximum set by the sequence length parameter is reached. The same sequence length should be used for training and evaluation.
            window_offset_step (int):
                Desired increase in the starting position of each test between evaluation steps in days. Keeps increasing until the smallest user's dataset is exhausted. This is most useful if the model is evaluated on the exact same data it has been trained on. The data procureres offline storage feature can be used to ensure parity. 
            prediction_length_step (int): 
                Desired increase in the prediction length of each tested batch between evaluation steps in days. Keeps increasing until prediction_length_max is reached. Important: For shift-based models the predictable time span is fixed. This function must be called with the correct parameters to ensure validity of results. If a model has been trained on a 1-day time shift, then the evaluation must have a maximum prediction length of 1 and a prediction length step size of 1.
            prediction_length_max (int):
                The desired maximum prediction length in days. Important: For shift-based models the predictable time span is fixed. This function must be called with the correct parameters to ensure validity of results. If a model has been trained on a 1-day time shift, then the evaluation must have a maximum prediction length of 1 and a prediction length step size of 1.
            user_treshold (float): 
                The amount of data a dataset must have to be used for evaluation. Accepts values from 0 to 1 which represent the fraction of the procured data's average length in days. If the average user has a length of 100 days and this is set to 0.5, then user data with a length of less than 50 will be ignored.
            graph_types (list[int]):
                Determines which graphes should be drawn after evaluation. Any combination of the numbers 1, 2 and 3 is valid, order is ignored.
            draw_vertical_contours (bool):
                Determines whether vertical contours should be drawn onto the bottom of the graph, reflecting the vertical axis's values in 2D to potentially improve readablity and aesthetics. 
            draw_vertical_contours (bool):
                Determines whether horizontal contours should be drawn onto the bottom of the graph, reflecting either horizontal axis's values in 2D to potentially improve readablity.
            use_colormap (bool):
                Determines wether a colormap is used to color individual surfaces depending on their accuracy/precision. If false, then a simple directional shading is used to improve readability.
            save_video (bool):
                Determines if a video should be saved to the 'evaluations' directory. If true, then the video saving process starts after the live graph has been closed, if it was generated. This process may take several minutes.
            save_image(bool):
                Determines if a image should be saved to the 'evaluations' directory. If true, then the video saving process starts after the live graph has been closed, if it was generated. 
            show_live (bool):
                Determines if the graph is shown in an interactive window immediatly after completion of the evaluation.
                
                
        """
        if self.extrapolation != "none":
            self.logger.critical("Warning: Using data extrapolation up to current datetime for evaluation purposes. This may heavily alter evaluation data if users are present whose data is significantly older.") 

        
        import matplotlib.pyplot as plt
        from matplotlib import cbook, cm
        from matplotlib.colors import LightSource, Normalize
        from matplotlib import animation


        test_datasets = [] # full datasets, not batched
        original_set_count = 0
        total_length = 0

        # make sure the original sequence is divisible by batch size to reproduce training circumstances, even though batches are not needed here, and send tensors to correct device
        for user_index in range(len(self.datasets)):
            for dataset_type in range(len(self.datasets[user_index])):
                if self.datasets[user_index][dataset_type] == None: continue
                # remove oldest samples to ensure batches all have equal size
                extra_samples = len(self.datasets[user_index][dataset_type]) % self.batch_size

                if self.drop_last == True:
                    if extra_samples > 0: 
                        self.datasets[user_index][dataset_type].tensors = tuple(subtensor[extra_samples:].to(self.model.device) for subtensor in self.datasets[user_index][dataset_type].tensors)

                new_len = len(self.datasets[user_index][dataset_type])
                if new_len != 0: 
                    test_datasets.append(self.datasets[user_index][dataset_type])
                    original_set_count += 1
                    total_length += new_len

        # remove users who's datasets are too short to prevent as they restrict the available space for offset shifts and as larger sets will have too much of an impact on the results
        if user_treshold != 0 and user_treshold != None:
            average_set_length = total_length/original_set_count
            self.logger.info(f"Average set length before threshold filtering: {average_set_length}.")
            length_threshold = user_treshold * average_set_length
            self.logger.info(f"Removing sets that have a length of less than {length_threshold}.")
            removed_user_count = 0
            for user_set in test_datasets:
                if len(user_set) < length_threshold: 
                    test_datasets.remove(user_set)
                    removed_user_count += 1
            
            self.logger.info(f"Removed {removed_user_count} datasets.")

        # determine if model is shift-based or regressive        
        training_mode = self.model.hparams.training_mode if hasattr(self.model.hparams, "training_mode") else "unknown"
        model_type = "regressive" if "regressive" in training_mode else "shift-based" # assume model is shift based unless it uses a specific hyper parameter
       
        timeslot_dim = test_datasets[0].tensors[0].size(1)

        prediction_length_max = prediction_length_max      # fixed for some models, given per parameters for other models, given in days
        prediction_length_step = prediction_length_step    # fixed for all models for now
        prediction_length_variations = prediction_length_max/prediction_length_step
        assert prediction_length_variations == int(prediction_length_variations), "Maximum prediction length must be divisible my prediction length steps."
        prediction_length_variations = int(prediction_length_variations)

        #assert (self.model.trained_shift == self.data_time_shift and prediction_time_max == self.data_time_shift) or self.model.supports_regression == True, "Model needs to support variable prediction time or prediction time and current time shift need to match the time shift the model was trained on."
        #assert (self.model.trained_shift == self.data_time_shift and prediction_time_step == self.data_time_shift) or (self.model.supports_regression == True and self.model.trained_time_step == prediction_time_step), "Model needs to support variable prediction time and needs to be trained on the given time step or prediction time and current time shift need to match the time shift the model was trained on."


        window_size_max = self.sequence_length
        window_size_step = window_size_step
        window_size_variations = window_size_max/window_size_step
        assert window_size_variations == int(window_size_variations), "Sequence length must be divisible by window size step size."
        assert model_type == "shift-based" or window_size_step > prediction_length_max, "Step size for window size variations must be greater than maximum prediction lenght for regressive models."
        window_size_variations = int(window_size_variations)

        window_offset_max = min([len(dataset) for dataset in test_datasets]) - window_size_max   # could be set to max(...) to utilize as much data as possible, but larger datasets will have a stronger impact on the results and the offset evaluation becomes ambivalent as larger offsets are only possible for larger datasets
        window_offset_max = window_offset_max - (window_offset_max % window_offset_step)
        window_offset_step = window_offset_step
        window_offset_variations = (window_offset_max/window_offset_step) + 1
        assert window_offset_variations == int(window_offset_variations), "Sequence length must be divisible by window offset step size."
        window_offset_variations = int(window_offset_variations)

        self.logger.info(f"Evaluating {len(test_datasets)} datasets on a {model_type} model.")
        self.logger.info(f"Varying window size from {window_size_step} to {window_size_max} days.")
        self.logger.info(f"Varying window offset from 0 to {window_offset_max} days.")
        self.logger.info(f"Varying prediction length from {prediction_length_step} to {prediction_length_max} days.")
        self.logger.info(f"Performing up to {window_size_variations} * {window_offset_variations} * {prediction_length_variations} = {window_size_variations*window_offset_variations*prediction_length_variations} prediction variations per user.")

        self.model.eval()
        with torch.no_grad():
            results = np.full((window_size_variations, window_offset_variations, prediction_length_variations), None)

            total_iteration_counter = 0
            for i_user in tqdm(range(len(test_datasets)), desc="User", position=0, unit_scale=False, bar_format="{desc:<20}{percentage:3.0f}%|{bar:90}|{n_fmt:>3s}/{total_fmt:3}", colour="#f7f5f2"):
                for i_window_size_index in tqdm(range(0, window_size_variations), desc="Window Size", position=1, leave=False, unit_scale=(window_size_step if window_size_step > 1 else False), bar_format="{desc:<20}{percentage:3.0f}%|{bar:90}|{n_fmt:>3s}/{total_fmt:3}", colour="#eae5de"):
                    i_window_size = window_size_step + (i_window_size_index * window_size_step)
                    for i_window_offset_index in tqdm(range(0, window_offset_variations), desc="Window Offset", position=2, leave=False, unit_scale=(window_offset_step if window_offset_step > 1 else False), bar_format="{desc:<20}{percentage:3.0f}%|{bar:90}|{n_fmt:>3s}/{total_fmt:3}", colour="#ddd6ca"):
                        i_window_offset = i_window_offset_index * window_offset_step
                        for i_prediction_length_index in tqdm(range(0, prediction_length_variations), desc="Prediction Length", position=3, leave=False, unit_scale=(prediction_length_step if prediction_length_step > 1 else False), bar_format="{desc:<20}{percentage:3.0f}%|{bar:90}|{n_fmt:>3s}/{total_fmt:3}", colour="#d0c7b6"):
                            i_prediction_length = prediction_length_step + (prediction_length_step * i_prediction_length_index)
                            #i_prediction_length_tuple = (i_prediction_length / timeslot_dim, i_prediction_length % timeslot_dim)
                            i_prediction_length_slots = i_prediction_length * timeslot_dim
                            i_window_end_slots = (i_window_offset + i_window_size) * timeslot_dim

                            if i_window_offset + i_window_size > len(test_datasets[i_user]): 
                                continue # end of users data reached

                            i_full_data = test_datasets[i_user][i_window_offset:i_window_offset + i_window_size]
                            i_input_data = None

                            # regressive models handle data differently and need correct additional settings
                            if model_type == "regressive":
                                self.model.prediction_total_length = i_prediction_length
                                #if hasattr(self.model, 'prediction_step_length'): self.model.prediction_step_length = i_prediction_length_tuple
                                i_input_data = (i_full_data[0][:-i_prediction_length], i_full_data[1][:-i_prediction_length], None) # cut off days at the end of the sequence to match training input length
                            else:
                                i_input_data = i_full_data # labels for shifted data are already in correct positions and full data can be provided

                            i_prediction = (self.model(i_input_data) > 0.5).int()
                           
                            if i_prediction.size(-1) == 1: # occurs for transformer based models
                                i_prediction = i_prediction.squeeze(-1)

                            i_prediction = i_prediction.clone().detach().flatten().cpu().numpy()[-i_prediction_length_slots:] # TODO: only take in last prediction step?

                            i_labels = i_full_data[-1][-i_prediction_length:].clone().detach().flatten().cpu().numpy() 

                            label_mask = np.isnan(i_labels) # make sure only data with available labels is evaluated

                            if results[i_window_size_index][i_window_offset_index][i_prediction_length_index] == None:
                                results[i_window_size_index][i_window_offset_index][i_prediction_length_index] = {"prediction": [], "label": []}

                            results[i_window_size_index][i_window_offset_index][i_prediction_length_index]["prediction"].extend(i_prediction[~label_mask].tolist())
                            results[i_window_size_index][i_window_offset_index][i_prediction_length_index]["label"].extend(i_labels[~label_mask].tolist())

                            total_iteration_counter += 1

            self.logger.info(f"Performed {total_iteration_counter} iterations.")

            # Create figure with reseved slots for all desired plots
            graph_type_count = len(graph_types) # TODO: Test with size 1
            fig, ax = plt.subplots(subplot_kw=dict(projection='3d'), nrows=2, ncols=graph_type_count)
            
            # Set up additional visual elements
            fig.set_size_inches(20, 10)
            #fig.supylabel("Close by pressing Control+W", color="white")
            fig.suptitle(self.logger.get_experiment_string(overwrite_version=self.version), color="white")
            fig.patches.extend([plt.Rectangle((0, 0), 0.999, 0.999, fill=True, facecolor=(0.094, 0.098, 0.101), hatch="ooo", alpha=1, zorder=-2, transform=fig.transFigure, figure=fig)])
            fig.patches.extend([plt.Rectangle((0.125,0.51),0.78,0.43,
                                  fill=True, facecolor='#222222', alpha=0.6, zorder=-1, edgecolor="#000000", linewidth=2,
                                  transform=fig.transFigure, figure=fig)])
            fig.patches.extend([plt.Rectangle((0.125,0.05),0.78,0.43,
                                  fill=True, facecolor='#222222', alpha=0.6, zorder=-1, edgecolor="#000000", linewidth=2,
                                  transform=fig.transFigure, figure=fig)])
            
            fig.text(0.095, 0.725, "Accuracy", rotation="vertical", fontsize="xx-large", fontweight="bold", color="white", horizontalalignment="center", verticalalignment="center")
            fig.text(0.095, 0.265, "Precision", rotation="vertical", fontsize="xx-large", fontweight="bold", color="white", horizontalalignment="center", verticalalignment="center")

            # set vertical position of all graphs to generate properly positioned rows
            for pos in range (0, graph_type_count):
                full_pos = (1, pos) if graph_type_count > 1 else 1
                l, b, w, h = ax[full_pos].get_position().bounds
                ax[full_pos].set_position([l, 0.09, w, h])
            for pos in range (0, graph_type_count):
                full_pos = (0, pos) if graph_type_count > 1 else 0
                l, b, w, h = ax[full_pos].get_position().bounds
                ax[full_pos].set_position([l, 0.55, w, h])
            
            # function to get unweighted average score across one dimension/one slice of the original array to reduce dimensionality
            def get_average_scores(one_d_array, score_type):
                sum_score = 0
                valid_days = 0
                for row in one_d_array:
                    cur_score = 0
                    if score_type == "Precision": 
                        cur_score = precision_score(row["label"], row["prediction"], zero_division=np.nan)   
                    elif score_type == "Accuracy":
                        cur_score = accuracy_score(row["label"], row["prediction"])

                    # catch case where precision can't be calculated when there are no positive labels
                    if not np.isnan(cur_score): 
                        valid_days += 1
                        sum_score += cur_score

                if valid_days == 0: return np.nan
                else: return (sum_score/valid_days)

            # function used to generate all graphs
            def generate_graph_4D_to_3D(figure, subplot, data_4D, flatten_axis, x_label, y_label, x_step, y_step, x_zero_based, y_zero_based, output_dim):

                # flatten and calculate score across one dimension; this reduces dimensionality by 2 since scores are calculated across all timeslots and then averaged across one dimension
                Z = np.apply_along_axis(get_average_scores, flatten_axis, data_4D, output_dim)

                original_y_axis_variations = Z.shape[0]
                original_x_axis_variations = Z.shape[1]

                # matplotlib doesn't like plotting an axis of length 1 as that reduces the 3D plot to a 2D plot, so duplicate that dimension to have two identical entries. Only neccessary when one value is kept constant due to evaluation settings.
                if 1 == Z.shape[0]: Z = np.concatenate((Z, Z), axis=0)
                if 1 == Z.shape[1]: Z = np.concatenate((Z, Z), axis=1)

                y_axis_variations = Z.shape[0]
                x_axis_variations = Z.shape[1]

                # Creating meshgrid; required by matplotlib to draw surfaces in 3D space
                x = np.linspace(0, x_axis_variations -1, x_axis_variations)
                y = np.linspace(0, y_axis_variations -1, y_axis_variations) # Check if correct contents
                X, Y = np.meshgrid(x, y)

                # generate one surface plot
                if use_colormap == False: 
                    ls = LightSource(90, 10)
                    subplot.plot_surface(X, Y, Z, rstride=1, cstride=1, lightsource=ls, shade=True, antialiased=True, color="white", alpha=0.85, edgecolor=(1,1,1,1)) #antialiased=False, shade=False) rstride=0.1, cstride=0.1, 
                else: 
                    subplot.plot_surface(X, Y, Z, rstride=1, cstride=1, shade=True, antialiased=True, cmap=cm.Greys_r, norm=Normalize(vmin=0.2, vmax=1), alpha=0.85, edgecolor=(1,1,1,1))

                # remember for animation    
                subplot.custom_x = X
                subplot.custom_y = Y
                subplot.custom_z = Z

                # configure visual elements for this plot
                self.logger._set_plot_style(subplot, figure)
                subplot.set_title(f"{x_label}, {y_label} → {output_dim}", color="white")
                subplot.patch.set_alpha(0.0)
                subplot.xaxis.set_ticks(range(0, original_x_axis_variations))
                subplot.yaxis.set_ticks(range(0, original_y_axis_variations))
                subplot.xaxis.set_ticklabels([(i * x_step + (x_step if x_zero_based==False else 0)) for i in range (0, original_x_axis_variations)])
                subplot.yaxis.set_ticklabels([(i * y_step + (y_step if y_zero_based==False else 0)) for i in range (0, original_y_axis_variations)])
                subplot.xaxis.set_label_text(f"{x_label} in days")
                subplot.yaxis.set_label_text(f"{y_label} in days")
                subplot.set_zlabel(f"{output_dim}")
                subplot.set_zlim(0, 1)
                if draw_horizontal_contours:
                    subplot.set_xlim(-1, x_axis_variations - 1)
                    subplot.set_ylim(0, y_axis_variations)
                    subplot.contour(X, Y, Z, zdir='y', offset=x_axis_variations + 2, levels=1, colors="#ddd6ca")
                    subplot.contour(X, Y, Z, zdir='x', offset=-1, levels=1, colors="#ddd6ca")
                if draw_vertical_contours:
                    subplot.contour(X, Y, Z, zdir='z', offset=0, cmap='gray')

            # get proper indexing for differently generated matplotlib ax arrays
            accuracy_ax_indices = [(0, acc_i) for acc_i in range (0,3)] if graph_type_count > 1 else (0,)
            precision_ax_indices = [(1, prec_i) for prec_i in range (0,3)] if graph_type_count > 1 else (1,)

            # generate accuracy plots
            if 1 in graph_types: generate_graph_4D_to_3D(fig, ax[accuracy_ax_indices[0]], results, 1, "Prediction Length", "Input Length", prediction_length_step, window_size_step, False, False, "Accuracy")
            if 2 in graph_types: generate_graph_4D_to_3D(fig, ax[accuracy_ax_indices[1]], results, 0, "Prediction Length", "Input Offset", prediction_length_step, window_offset_step, False, True, "Accuracy")
            if 3 in graph_types: generate_graph_4D_to_3D(fig, ax[accuracy_ax_indices[2]], results, 2, "Input Offset", "Input Length", window_offset_step, window_size_step, True, False, "Accuracy")
            # generate precision plots
            if 1 in graph_types: generate_graph_4D_to_3D(fig, ax[precision_ax_indices[0]], results, 1, "Prediction Length", "Input Length", prediction_length_step, window_size_step, False, False, "Precision")
            if 2 in graph_types: generate_graph_4D_to_3D(fig, ax[precision_ax_indices[1]], results, 0, "Prediction Length", "Input Offset", prediction_length_step, window_offset_step, False, True, "Precision")
            if 3 in graph_types: generate_graph_4D_to_3D(fig, ax[precision_ax_indices[2]], results, 2, "Input Offset", "Input Length", window_offset_step, window_size_step, True, False, "Precision")

            
            if show_live: 
                #manager = plt.get_current_fig_manager()
                #manager.full_screen_toggle()
                plt.show()
                

            if save_image == True or save_video == True:
                os.makedirs("evaluations", exist_ok=True)
                if save_image:
                    img_file_type = "png"
                    full_image_path = full_video_path = os.path.join("evaluations", self.logger.get_experiment_string(file_friendly=True, overwrite_version=self.version) + "." + img_file_type)
                    fig.savefig(full_image_path)
                    self.logger.info(f"Image stored to {full_image_path}.")
                if save_video:
                    def update(frame):
                        angle_norm = (frame + 180) % 360 - 180
                        for row_index in range(0,2):
                            if graph_type_count > 1:
                                for column_index in range(0, graph_type_count):
                                    ax[row_index, column_index].view_init(ax[row_index, column_index].elev, angle_norm)#, roll+1)
                            else:
                                ax[row_index].view_init(ax[row_index].elev, angle_norm)#, roll+1)

                        rotate_light = False # inconsistent results
                        if rotate_light:
                            #new_surf_color = new_ls.shade_rgb(np.ones((ax[0,1].custom_z.shape[0], ax[0,1].custom_z.shape[1], 3)), ax[0,1].custom_z, blend_mode="soft", vert_exag=2) # can be used instead of lightsourced itself with facecolors=new_surf_color
                            for subplot in np.nditer(ax): 
                                if hasattr(subplot, "custom_surface"): subplot.custom_surface.remove()
                                new_ls = LightSource(90 - frame, 0)
                                subplot.custom_surface = subplot.plot_surface(subplot.custom_x, subplot.custom_y, subplot.custom_z, rstride=1, cstride=1, lightsource=new_ls, shade=True, antialiased=True, color="white", alpha=0.85, edgecolor=(1,1,1,1)) 

                    self.logger.info("Generating animation file. This may take several minutes.")
                    os.makedirs("evaluations", exist_ok=True)

                    video_file_type = "gif"
                    full_video_path = os.path.join("evaluations", self.logger.get_experiment_string(file_friendly=True, overwrite_version=self.version) + "." + video_file_type)

                    ani = animation.FuncAnimation(fig=fig, func=update, frames=360, interval=50)
                    ani.save(filename=full_video_path, writer="pillow")
                    self.logger.info(f"Video stored to {full_video_path}.")
                


    """Performs a prediction based on the initially given parameters. Standardizes the results of different models to a consistent output format, optionally returns labels if the are available and may print evaluation to console."""
    def predict(self, print_data=False, use_formatting=False):
        # TODO: 
            # - Rework this to only process and return relevant data? Currently works with multiple batches and if output count does not match input count then incorrect console logs are produced
            # - Make sure return values are easily interpretable and fit the 'days' input. Outputs should probably just be just of length: 'days'

        if self.extrapolation == "none":
            self.logger.critical("Warning: Using no data extrapolation for predictions. This may lead to unexpected results for users whose data has not been updated recently. Productive predictions should always be performed with extrapolation enabled.") 
        
        if self.version == None:
            raise ValueError("No version has been provided and no trained model could be loaded.")
        if self.days == None:
            raise ValueError("No prediction length has been provided.")

        self.logger.headline("Starting Prediction")
        self.logger.info(f"Predicting starting from {self.date}.")
        self.logger.info(f"Predicting the next {self.days} days.")


        one_user_mode = False
        input_tensors = None
        label_tensor = None
        try:
            if len(self.datasets) == 1: 
                one_user_mode = True
                input_tensors = self.datasets[0][0].tensors[0:-1]
                label_tensor = self.datasets[0][0].tensors[-1] if len(self.datasets[0][0].tensors[-1]) > 0 else None
            else:     
                input_tensors = self.datasets[0].tensors[0:-1]
                label_tensor = self.datasets[0].tensors[-1] if len(self.datasets[0].tensors[-1]) > 0 else None
        except:
            raise ValueError("The data procured is invalid.")

        shape_string = ""
        for input_tensor in input_tensors:
            shape_string += str(input_tensor.shape) + ", "
        shape_string = shape_string[0:-2]

        used_dataset = self.datasets[0] if one_user_mode == False else self.datasets[0][0]

        self.logger.info(f"Performing prediction on dataset of shape {shape_string}. ")

        # predict with the model
        prediction_trainer = pl.Trainer(inference_mode=True, logger=CSVLogger("predictions"), default_root_dir=None)
        prediction_dataLoader = DataLoader(used_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.workers)

        results = prediction_trainer.predict(self.model, dataloaders=prediction_dataLoader)
        result_count = len(results)
        results = torch.concat(results) #, ckpt_path=self.full_ckpt_path))

        if results.size(1) != 52: # only occurs for obsolete flattening transformer
            self.logger.info(f"Changing view on data to list results.")
            results = results.view(-1, 52)
        if results.size(-1) == 1: # occurs for transformer based models
            self.logger.info(f"Squeezing data to list results.")
            results = results.squeeze(-1)
        if results.size(-2) != label_tensor.size(-2): # occurs for all models that return fewer output then inputs
            self.logger.info(f"Model returned {results.size(-2)} results when {label_tensor.size(-2)} labels were provided. Adjusting label data for comparison.")
            seq_length = self.batch_size # TODO: update this to be actual sequence length; should be independet from batch size
            split_count = math.ceil(label_tensor.size(-2)/seq_length)
            return_seq_len = result_count/split_count
            assert return_seq_len == float(int(return_seq_len))
            return_seq_len = int(return_seq_len)
            new_label_tensor = None
            for seq_index in range(0, split_count):
                start_seq_index = -(seq_index*seq_length) - return_seq_len
                end_seq_index = -(seq_index*seq_length)

                i_partial_result = None
                if end_seq_index == 0: i_partial_result = label_tensor[..., start_seq_index:, :]
                else: i_partial_result = label_tensor[..., start_seq_index:end_seq_index:, :]

                if new_label_tensor == None: new_label_tensor = i_partial_result
                else: new_label_tensor = torch.cat((new_label_tensor, i_partial_result), -2)
            
            label_tensor = new_label_tensor
            if label_tensor.size() != results.size(): self.logger.critical(f"Failed to adjust labels. New label shape: {label_tensor.size()}")
            else: self.logger.info("Labels have been adjusted.")

        # optionally print results to console and evaluate
        if print_data:
            timeslots_per_day = 52
            used_weekdays = {0,1,2,3,4,5}
            start_time = "08:00:00"
            end_time = "20:45:00"
            end_date = date.fromisoformat(str(self.date)) if self.date != None else date.today()
            end_date += timedelta(days=self.days - 1)
            
            output_days_count = len(results)
            remaining_days = output_days_count 
            missing_days = 0
            day_index = 0
            while remaining_days >= 0:
                i_date = end_date - timedelta(days=day_index)
                day_index += 1
                if i_date.weekday() not in used_weekdays:
                    missing_days += 1
                    remaining_days += 1
                remaining_days -= 1

            output_days_count += missing_days
            
            data_headers = pd.date_range(start=f"01.01.1999 {start_time}", end=f"01.01.1999 {end_time}", freq='15T').strftime('%H:%M')
            #data_headers = pd.timedelta_range(start=datetime.timedelta(hours=6), end=datetime.timedelta(hours=23, minutes=45), freq='15T').delta.abs().components[0]#strftime('%H:%M')

            has_labels = False
            if label_tensor is not None and len(label_tensor) > 0: 
                if results.shape != label_tensor.shape:
                    self.logger.info(f"Model results do not match provided label data. Results can not be verified. Result shape: {results.shape} - Label shape: {label_tensor.shape}")
                elif len(label_tensor[~label_tensor.isnan()]) == 0:
                    self.logger.info("No Label Data has been provided, so results can not be verified.")
                else:
                    has_labels = True
                    self.logger.info("Fitting label data has been provided.")

            total_predictions = 0
            nan_labels = 0
            guessed_home = 0
            was_home = 0
            overlap_home = 0
            false_positives = 0
            true_positives = 0
            index = 0
            day_count = len(results)
            last_date = end_date - timedelta(days=output_days_count)
            for result in results:
                index += 1
                last_date = last_date + timedelta(days=1)
                while last_date.weekday() not in used_weekdays:
                    last_date = last_date + timedelta(days=1)

                self.logger.headline(f"Result {index}, date {last_date}:")
                # try to print in formatted style if headers are available
                if use_formatting and (data_headers is not None) and (len(data_headers) == len(result)):
                    for result_index, data_header in enumerate(data_headers):
                        # TODO: Check result size and see if there is a difference between result and result.item
                        i_result = result[result_index].item()
                        i_result_string_num = (" " + str(round(i_result, 3))) if i_result > 0 else str(round(i_result, 3))
                        i_result_string_eval =  "Absent "
                        if i_result > 0.5:
                            i_result_string_eval = "Present"
                            guessed_home += 1

                        log_string = f"{data_header}: Prediction = {i_result_string_num:<6} = {i_result_string_eval}"

                        if has_labels: 
                            i_label = label_tensor[index-1][result_index].item()
                            i_label_string_num = str(i_label)
                            i_label_string_eval = "-------"
                            if i_label == 1:
                                i_label_string_eval = "Present"
                                was_home += 1  
                            elif i_label == 0:
                                i_label_string_eval = "Absent "

                            i_label_match_string = "Incorrect" 
                            
                            if i_label != 0 and i_label != 1:
                                i_label_match_string = "---------"
                                nan_labels += 1
                            if i_label_string_eval != "-------":
                                # correct prediction
                                if i_label_string_eval == i_result_string_eval:
                                    i_label_match_string = "Correct"
                                    overlap_home += 1

                                    if i_result_string_eval == "Present":
                                        true_positives += 1
                                # false positives
                                elif i_result_string_eval == "Present":
                                    false_positives += 1


                            log_string += f"  <>  {i_label_string_eval} = {i_label_string_num} = Label"
                            log_string += f"  <>  {i_label_match_string}"

                        self.logger.info(log_string)
                        total_predictions += 1
                # otherwise just print output tensors
                else:    
                    self.logger.info(str(result))

            if has_labels:
                sk_mask = ~label_tensor.isnan()
                filtered_results = (results[sk_mask] > 0.5).type(torch.IntTensor).detach().cpu().numpy()
                filtered_labels = label_tensor[sk_mask].detach().cpu().numpy()
                sk_precision = round(100 * precision_score(filtered_labels, filtered_results), 3)
                sk_accuracy = round(100 * accuracy_score(filtered_labels, filtered_results), 3)

                precision = round(100 * true_positives/(false_positives + true_positives), 3) if (false_positives + true_positives) > 0 else 0
                accuracy = round(100 * overlap_home/(total_predictions - nan_labels), 3) if (total_predictions - nan_labels > 0) else 0

                differences = (results - label_tensor)
                average_difference = torch.mean(torch.abs(differences.nan_to_num()))

                self.logger.headline("Overall result:")
                self.logger.info(f"Average difference before classification:    {average_difference}")
                self.logger.info(f"Model predicted that user would be home      {guessed_home} times")
                self.logger.info(f"User was actually home                       {was_home} times")
                self.logger.info(f"Correct positive predictions:                {true_positives:<5} |  {precision}% precision")
                self.logger.info(f"Correct positive and negative predictions:   {overlap_home:<5} |  {accuracy}% accuracy")

                if sk_precision != precision or sk_accuracy != accuracy:
                    self.logger.critical(f"Warning: Metrics do not match. SK-Accuracy: {sk_accuracy}, SK-Precision: {sk_precision}")

     
        return results, None, label_tensor

        """
        # Prediction for just one timeslot
        likelyhood = 0.8
        prediction = likelyhood > 0.5
        expected_result = True # must explicitly be 'None' if not found
        
        # provide verbal output for generated prediction
        verbal_prediction = "someone" if prediction == True else "no one"
        verbal_household = self.household
        verbal_time = self.date
        verbal_certainty = str(likelyhood*100 if prediction == True else (1 - likelyhood)*100) + "%"

        self.logger.info(f"The model has predicted that {verbal_prediction} is present in the household {verbal_household} at {verbal_time} o'clock with a certainty of {verbal_certainty}.")

        if expected_result is not None:
            verbal_expected_result = "present" if expected_result else "not present"
            verbal_congruency = "correct" if (prediction == expected_result) else "incorrect"
            self.logger.info(f"The data used to make the prediction was already labeled as '{verbal_expected_result}'. The prediction is therefore {verbal_congruency}.")

       
        return (prediction, likelyhood, expected_result)
        """

def main():
    # --- define command line arguments ---
    parser = argparse.ArgumentParser()

    # define task
    parser.add_argument("--train", action="store_true", help="When this flag is provided a new model will be trained.")
    parser.add_argument("--predict", action="store_true", help="When this flag is provided a presence prediction will be performed on a pre-trained model.")
    parser.add_argument("--evaluate", action="store_true", help="When this flag is provided multiple presence predictions with varied inputs will be performed on a pre-trained model.")

    # define data and model (mandatory for all tasks; default values will be provided if parameters are omitted)
    parser.add_argument("--data", action="store", help="Name of the data procurement module (OR DATA LOADER?), located in the 'data' sub-directory. This file must implement a class with the functions load() which loads and returns unprocessed data and the function process() to load processed data and return a DataLoader to be used by PyTorch. The procurer may optionally accept parameters for the household and datetime to load specific data.")
    parser.add_argument("--model", action="store", help="Name of the (lightning) module defining the model to be used, located in the 'models' sub-directory. The module must be contained in the given file and the module's class name must have the same name as file name.")

    # additional parameters for prediction; not neccessary for training
    parser.add_argument("--days", action="store", type=int, help="Mandatory to perform a prediction, optional for training. Must contain the amount of days you want to predict, including the current day.")
    parser.add_argument("--extrapolation", action="store", help="For real-life predictions, this should always be set to 'now'. Alternatively supports 'none' and 'last', only used when intentionally performing test prediction for past points in time in conjunction with the date parameter.")
    parser.add_argument("--date", action="store", help="Optional, mainly used for individual test predictions. Not will artifically prolong or truncate available data before processing.")

    # additional optional parameters for training; not neccessary for prediction 
    parser.add_argument("--epochs", action="store", type=int, help="The number of epochs the training should run for.")
    parser.add_argument("--tostorage", action="store_true", help="If this argument is given data should be saved to a local storage using the given DataProcurer.")
    parser.add_argument("--fromstorage", action="store_true", help="If this argument is given data should be loaded from a local storage using the given DataProcurer.")
    parser.add_argument("--storereadable", action="store_true", help="Warning: This may generate a high amount of local files. If this argument is provided then raw data and processed data will be stored additionally in a readable format, independently from other parameters. This data can not be used as an input ")
    parser.add_argument("--storagename", action="store", help="The name of the text file used to store/retrieve data from/to locally. Must be located within the 'data/storage'-directory. The filename must have the .txt extension and the parameter must be given with no file extension.")
    parser.add_argument("--split", action="store", type=int, help="Optional for predictions and training. This can be used to manually set the amount of validation data at the end of the procured samples, which will not be used for training. Given as a number between 0 and 100. For productive usage, set this to 0.")
    parser.add_argument("--accelerator", action="store", help="Used accelerator. Default value is auto, which will use CUDA cores if available, otherwise CPU. Options: 'cpu', 'gpu', 'tpu', 'ipu', 'auto'.")

    # additional parameters for both training and predictions
    parser.add_argument("--version", action="store", help="Mandatory to perform a prediction, optional for training. Must contain the lightning version number of the directory containting the desired .ckpt file. This file will be used to reconstruct a trained model.")
    parser.add_argument("--shift", action="store", help="Optional for predictions and training. The amount of shift in unknown past data may be given in the format DAYS:TIMESLOTS. For example, if one wants to train a model to look one day into the future, use '--shift 1:0'.")
    parser.add_argument("--user", action="store", type=int, help="Internal user ID used to retrieve parameters for the webhook.")
    parser.add_argument("--batchsize", action="store", type=int, help="Determines how many days of input the model receives at once.")

    # define logging behaviour to prevent spamming files on certain systems (e.g. if executed on server)
    parser.add_argument("--logging", action="store", choices=["full", "text", "console", "none"], help="Defines the amount of output generated during training or prediction. 'Console' will generate console outputs, 'text' will additionally save these to a file, 'full' will additionally generate and save images.")
    
    args_space = parser.parse_known_args()[0]
    processed_args = vars(args_space)

    print()
    print(f"--- Starting new presence prediction process ---")
    print(f"Arguments: {args_space}.")    
    print()

    # --- first sanity check for arguments  ---
    if sum((processed_args["train"], processed_args["predict"], processed_args["evaluate"])) > 1:
        print("Cannot train and predict at the same time. Only one of these arguments must be provided. Canceling execution.")
        return
    if sum((processed_args["train"], processed_args["predict"], processed_args["evaluate"])) < 1: 
        print("No action was specified. Defaulting to training mode.")
        processed_args["train"] = True
        processed_args["predict"] = False
        processed_args["evaluate"] = False
    if processed_args["predict"]:
        if not processed_args["version"]:
            print("Since a trained model is needed to perform a prediction, the version argument is mandatory but has been omitted. Canceling execution.")
            return
        if not processed_args["days"]:
            print("Since a prediction is performed for a specific length, the days argument is mandatory but has been omitted. Canceling execution.")
            return
        
    for filename in [processed_args["data"], processed_args["model"], processed_args["storagename"], processed_args["version"]]:
        if filename == None: continue

        cleanFileName = "".join(c for c in filename if (c.isalnum() or c == "_"))
        if filename != cleanFileName: 
            print("Invalid filename given. Canceling execution.")
            return
   
    # --- forward command line inputs to presence_prediction class instance  ---

    # create new presence prediction
    new_presence_prediction = presence_prediction(
        model_file = processed_args["model"], 
        data_procurer_file = processed_args["data"], 
        data_time_shift = processed_args["shift"],
        data_from_storage = processed_args["fromstorage"] if processed_args["fromstorage"] == True else None, 
        data_to_storage = processed_args["tostorage"] if processed_args["tostorage"] == True else None, 
        data_storage_filename = processed_args["storagename"], 
        data_to_readable_file = processed_args["storereadable"],
        version = processed_args["version"],
        epochs = processed_args["epochs"],
        logging_mode = processed_args["logging"],
        date = processed_args["date"],
        days = processed_args["days"],
        user = processed_args["user"],
        extrapolation = processed_args["extrapolation"], 
        split = processed_args["split"],
        batch_size = processed_args["batchsize"],
        accelerator = processed_args["accelerator"]
    )

    if processed_args["train"]: 
        # train the model
        trained_model = new_presence_prediction.train()
        return trained_model
    
    elif processed_args["predict"]:
        # perform the prediction 
        prediction, certainty, expected_result = new_presence_prediction.predict(print_data=True, use_formatting=True)

        # return prediction
        return prediction, certainty, expected_result
    elif processed_args["evaluate"]:
        # perform the prediction 
        new_presence_prediction.evaluate()
    


if __name__ == "__main__":
    main()