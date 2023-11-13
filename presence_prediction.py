import argparse
import importlib
import os
import warnings
import torch
import pandas as pd
import pytorch_lightning as pl
import numpy as np

from datetime import date, timedelta
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint 
from torch.utils.data import DataLoader, TensorDataset

import helpers.logging


class presence_prediction:
    default_model_file = "Transformer_V1_full_fix"       # python file within the 'models' directory, containing a lightning module.
    default_data_procurer_file = "singleuser_V1"    # python file within the 'data' directory, containing a data_procurer.
    default_data_from_storage = False           # wether data should be retrieved from local storage if available.
    default_data_to_storage = False             # wether data should be saved to local storage.
    default_data_to_readable_file = False       # wether data should be saved in a readable format in addition to the local storage format. Independent from local storage. 
    default_data_storage_file = "auto"          # local data storage name. If "auto" is given, it will automatically be resolved using datestrings.
    default_logging_mode = "CONSOLE"            # defines the amount of logging. 'Full' generates text log files and images. 'Console' generates no files. 
    default_worker_count = 0                    # defines how many threads are used for the data loaders.
    default_epochs = 12                         # defines for how many epochs the training should last.
    default_accelerator = "cpu"                 # defines which type of processor is used (GPU or CPU)

    live_show_graph = True
    live_save_graph = True


    def __init__(self, model_file=None, data_procurer_file=None, data_from_storage=None, data_to_storage=None, data_storage_filename=None, data_to_readable_file=None, version=None, logging_mode=None, household=None, date=None, days=None, epochs=None, accelerator=None, workers=None):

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
        self.data_to_readable_file = data_to_readable_file if data_to_readable_file is not None else self.default_data_to_readable_file
        self.data_storage_file = data_storage_filename if data_storage_filename is not None else self.default_data_storage_file
        self.logging_mode = logging_mode if logging_mode is not None else self.default_logging_mode
        self.log_base_directory = os.path.join("training_results", self.model_file)
        self.epochs = (epochs if epochs is not None else self.default_epochs)
        self.workers = workers if workers is not None else self.default_worker_count
        self.accelerator = accelerator if accelerator is not None else self.default_accelerator
        self.datasets = None
        self.household = household
        self.date = date
        self.days = days
        self.version = version
        

        # initialize logger
        self.logger = helpers.logging.logger(self.logging_mode)

        # initialize trainer (for logging)
        checkpoint_callback = ModelCheckpoint(
            filename="manual_ckpt",
            save_top_k=1, 
            monitor='val_loss', 
            mode='min'
        ) 
        if not os.path.exists(self.log_base_directory): os.makedirs(self.log_base_directory)
        self.trainer = pl.Trainer(max_epochs=self.epochs + 1, log_every_n_steps=1, accelerator=self.accelerator, devices="auto", default_root_dir=self.log_base_directory, callbacks=[checkpoint_callback, self.logger], logger=CSVLogger(save_dir=self.log_base_directory), num_sanity_val_steps=-1)
        self.log_directory = self.trainer.logger.log_dir
        self.logger.set_experiment_info(self.log_directory, self.trainer.logger.version, self.model_file, self.data_procurer_file, self.data_from_storage)


        # log all given information
        self.logger.headline("Initializing new presence prediction")
        self.logger.info("Used options for presence predition: ")
        self.logger.info(f"File for data procurement: '{self.data_procurer_file}'" + (" was given. " if data_procurer_file is not None else " was used by default."))
        self.logger.info(f"File for (lightning) model definition: '{self.model_file}'" + (" was given. " if model_file is not None else " was used by default."))
        self.logger.info(f"Gathering data locally: '{self.data_from_storage}'" + (" was given. " if data_from_storage is not None else " was used by default."))
        self.logger.info(f"Storing data locally: '{self.data_to_storage}'" + (" was given. " if data_to_storage is not None else " was used by default."))
        self.logger.info(f"Local data storage file: '{self.data_storage_file}'" + (" was given. " if data_storage_filename is not None else " was used by default."))
        self.logger.info(f"Storing data in readable format: '{self.data_to_readable_file}'" + (" was given. " if data_to_readable_file is not None else " was used by default."))
        self.logger.info(f"Logging mode: '{self.logging_mode}'" + (" was given. " if logging_mode is not None else " was used by default."))
        self.logger.info(f"Amount of workers for DL: '{self.default_worker_count}'" + (" was given. " if workers is not None else " was used by default."))
        self.logger.info(f"Used accelerator: '{self.accelerator}'" + (" was given. " if accelerator is not None else " was used by default."))
        self.logger.info(f"Number of epochs for training: '{self.epochs}'" + (" was given. " if epochs is not None else " was used by default."))
        self.logger.info(f"Version: '{self.version}'" + (" was given. " if version is not None else " was given, starting with fresh model."))

        #self.trainer = pl.Trainer(max_epochs=2,log_every_n_steps=4, accelerator="cpu", devices="auto")
        #print(f"LOGGER2 EARLY: {self.trainer.logger.log_dir}")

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
        #self.data_procurer = data_procurer(self.data_module, self.model.logger, )
        self.logger.info(f"Data procurer {self.data_procurer.__class__.__name__} loaded succesfully.")

        self.datasets = self.data_procurer.load(self.household, self.date, self.days) # TODO: need correct args to procure correct data?

        # initialize model
        self.logger.headline(f"Loading model {self.model_file}")
        self.model_name = self.model_file
        self.model_module_class = getattr(importlib.import_module("models." + self.model_file), self.model_name)
        self.model = self.model_module_class(
            self.datasets[0].tensors[0].shape[-1],
            self.datasets[0].tensors[1].shape[-1] if len(self.datasets[0].tensors) > 2 else None, # 2 input, 1 label
            self.datasets[0].tensors[2].shape[-1] if len(self.datasets[0].tensors) > 3 else None # 3 input, 1 label
        )

        self.logger.info(f"Model {self.model.__class__.__name__} loaded successfully.")

        # load trained version of the model
        if self.version != None:
            self.version_directory_path = os.path.join("training_results", self.model_file, "lightning_logs", "version_" + self.version, "checkpoints") # potentially replace this with more adjustable path
            
            all_ckpt_files = [filename for filename in os.listdir(self.version_directory_path) if filename.endswith(".ckpt")]
            all_ckpt_files.sort()
            
            if len(all_ckpt_files) <= 0:
                raise ValueError(f"No trained model could not be found at: {self.version_directory_path}.")
            
            found_filename = all_ckpt_files[-1]
            self.full_ckpt_path = os.path.join(self.version_directory_path, found_filename)
            self.logger.info(f"Loading from version {self.version}, checkpoint '{found_filename}'.")

            # load previously trained state for the model
            #self.model = self.model.load_from_checkpoint(self.full_ckpt_path) # may be adjust to fit differently shaped data by first inspecting the dataset and then passing params, e.g. in_dim=128, out_dim=10
            self.model = self.model_module_class.load_from_checkpoint(self.full_ckpt_path)
            #self.model_stats = torch.load(self.full_ckpt_path)
            #self.logger.set_starting_epoch(self.model_stats['epoch'])
            #self.logger.info(f"Model loaded from {self.model_stats['epoch']} epochs of training.")
            #print(next(model.parameters()))
        else:
            self.logger.info("No trained version of the model was given.")

        # TODO: Make sure these aren't important
        warnings.filterwarnings("ignore", ".*does not have many workers.*")
        warnings.filterwarnings("ignore", ".*Experiment logs directory.*")
        
        

    def train(self):
        self.logger.headline("Starting Training")
        self.logger.info(f"Storing results in version {self.trainer.logger.version}.")

        # set data
        # TODO: Shuffle if sorting is irrelevant (not the case for time series')
        # TODO: Make sure last batch is big enough.
        self.train_dataloader = DataLoader(self.datasets[0], batch_size=32, shuffle=False, num_workers=self.workers)
        self.val_dataloader = DataLoader(self.datasets[1], batch_size=32, shuffle=False) if len(self.datasets) > 1 else None

        # output training data stats
        train_samples = len(self.datasets[0])
        train_batch_size = self.train_dataloader.batch_size
        train_unlabeled = torch.isnan(self.datasets[0].tensors[-1])
        train_labeled_count = np.count_nonzero(~train_unlabeled)
        train_unlabeled_count = np.count_nonzero(train_unlabeled)
        train_total_label_fields_count = train_labeled_count + train_unlabeled_count
        train_positive_labeled = self.datasets[0].tensors[-1] == 1
        train_positive_count = np.count_nonzero(train_positive_labeled)
        
        self.logger.info(f"Training set:") 
        self.logger.info(f"- {train_samples} samples with batch size of {train_batch_size}.") 
        self.logger.info(f"- {round((train_labeled_count/train_total_label_fields_count) * 100)}% of all data is labeled with {train_labeled_count} labels.")
        self.logger.info(f"- {round((train_positive_count/train_labeled_count) * 100)}% of labeled data has label 1.")

        # output validation data stats
        if len(self.datasets) > 1:
            val_samples = len(self.datasets[1])
            val_batch_size = self.val_dataloader.batch_size
            val_unlabeled = torch.isnan(self.datasets[1].tensors[-1])
            val_labeled_count = np.count_nonzero(~val_unlabeled)
            val_unlabeled_count = np.count_nonzero(val_unlabeled)
            val_total_label_fields_count = val_labeled_count + val_unlabeled_count
            val_positive_labeled = self.datasets[1].tensors[-1] == 1
            val_positive_count = np.count_nonzero(val_positive_labeled)
            
            self.logger.info(f"Validation set:") 
            self.logger.info(f"- {val_samples} samples with batch size of {val_batch_size}.") 
            self.logger.info(f"- {round((val_labeled_count/val_total_label_fields_count) * 100)}% of all data is labeled with {val_labeled_count} labels.")
            self.logger.info(f"- {round((val_positive_count/val_labeled_count) * 100)}% of labeled data has label 1.")
        else:
            self.logger.info("No validation data set has been provided.")


        # start visual logging
        self.logger.start_auto_graph(self.model, self.epochs, self.train_dataloader, self.live_show_graph, self.live_save_graph)

        # fit model
        self.trainer.fit(self.model, self.train_dataloader, self.val_dataloader)

        torch.save(self.model.state_dict(), os.path.join(self.log_directory, "checkpoints", "final_torch_states.pth"))
        torch.save(self.model.optimizers().optimizer.state_dict(), os.path.join(self.log_directory, "checkpoints", "final_torch_optimizer.pth"))

        self.logger.show_graph_permanently()
        self.logger.info(f"Training ended.")

        return self.logger.logging_directory


    def predict(self, print_data=False, use_formatting=False):
        if self.household == None or self.date == None:
            raise ValueError("Can not perform prediction on this dataset as household or datetime have not been provided.")
        
        #if self.version == None:
        #    raise ValueError("No version has been provided and no trained model could be loaded.")

        self.logger.headline("Starting Prediction")
        self.logger.info(f"Predicting starting from {self.date}.")
        self.logger.info(f"Predicting the next {self.days} days.")

        input_tensors = None
        label_tensor = None
        try:
            input_tensors = self.datasets[0].tensors[0:-1]
            label_tensor = self.datasets[0].tensors[-1] if len(self.datasets[0].tensors[-1]) > 0 else None
        except:
            raise ValueError("The data procured is invalid.")

        shape_string = ""
        for input_tensor in input_tensors:
            shape_string += str(input_tensor.shape) + ", "
        shape_string = shape_string[0:-2]

        self.logger.info(f"Performing prediction on dataset of shape {shape_string}. ")

        # disable randomness, dropout, etc...
        #self.model.eval()
        #self.model.freeze()

        
        results = None 

        # TODO Test predictions immediatly after training?
        # TODO Why is there no logging?
        # TODO https://discuss.pytorch.org/t/inconsistent-results-when-printing-variables/111902/19 update pytorch?
        # TODO use scilearn metrics


        # predict with the model

        #prediction_trainer = pl.Trainer()

        prediction_dataLoader0 = DataLoader(self.datasets[0], batch_size=32, shuffle=False, num_workers=self.workers)
        #prediction_dataLoader1 = DataLoader(TensorDataset(input_tensors[0]), batch_size=32, shuffle=False, num_workers=self.workers)
        #prediction_dataLoader2 = DataLoader(TensorDataset(input_tensors[1]), batch_size=32, shuffle=False, num_workers=self.workers)

        #print(self.datasets[0].tensors)
        
        #results = torch.concat(prediction_trainer.predict(self.model, dataloaders=prediction_dataLoader0))
        #results = prediction_trainer.predict(self.model, dataloaders=[prediction_dataLoader1, prediction_dataLoader2])
        results = self.model(self.datasets[0].tensors)
        if results.size(1) != 72:
            results = results.view(-1, 72)

        #if len(input_tensors) == 1: results = self.model(input_tensors[0]) 
        #elif len(input_tensors) == 2: results = self.model(input_tensors[0], input_tensors[1]) 
        #elif len(input_tensors) == 3: results = self.model(input_tensors[0], input_tensors[1], input_tensors[2]) 
        # TODO: what happens, if input shape does not match the shape the model is trained on?

        if print_data:
            # optionally get pretty formatting for output
            start_date = str(self.date) + " 06:00:00"
            end_date = str(self.date) + " 23:55:00" # str(datetime.date.fromisoformat(processed_args["date"]) + datetime.timedelta(days=int(processed_args["days"]))) + ' 23:59:00'
            data_headers = pd.date_range(start=start_date, end=end_date, freq='15T').strftime('%H:%M')
            #data_headers = pd.timedelta_range(start=datetime.timedelta(hours=6), end=datetime.timedelta(hours=23, minutes=45), freq='15T').delta.abs().components[0]#strftime('%H:%M')
            

            has_labels = False
            if label_tensor is not None and len(label_tensor) > 0: 
                if results.shape != label_tensor.shape:
                    self.logger.info("Model results do not match provided label data. Results can not be verified.")
                elif len(label_tensor[~label_tensor.isnan()]) == 0:
                    self.logger.info("No Label Data has been provided, so results can not be verified.")
                else:
                    has_labels = True
                    self.logger.info("Label data has been provided.")

            total_predictions = 0
            nan_labels = 0
            guessed_home = 0
            was_home = 0
            overlap_home = 0
            false_positives = 0
            true_positives = 0
            index = 0
            day_count = len(results)
            for result in results:
                index += 1
                self.logger.headline(f"Result {index}, date {date.fromisoformat(self.date) - timedelta(days=day_count - index)}:")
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
                precision = round(100 * true_positives/(false_positives + true_positives), 3) if (false_positives + true_positives) > 0 else 0
                accuracy = round(100 * overlap_home/(total_predictions - nan_labels), 3) if (total_predictions - nan_labels > 0) else 0
                differences = (results - label_tensor)
                average_difference = torch.mean(torch.abs(differences.nan_to_num()))
                self.logger.headline("Overall result:")
                self.logger.info(f"Average difference between label data and prediction: {average_difference}")
                self.logger.info(f"Model predicted that user would be home {guessed_home} times.")
                self.logger.info(f"User was actually home {was_home} times.")
                self.logger.info(f"Correct positive predictions: {true_positives}, {precision}% precision.")
                self.logger.info(f"Correct positive and negative predictions: {overlap_home}, {accuracy}% accuracy.")

     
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
    parser.add_argument("-t", "--train", action="store_true", help="When this flag is provided a new model will be trained. If neither 'train' nor 'predict' is provided, 'train' will be used as a fallback.")
    parser.add_argument("-p", "--predict", action="store_true", help="When this flag is provided a presence prediction for a given household will be performed on a pre-trained model.")

    # TODO: SHOULD THIS RETURN TENSORS OR DATA LOADER?????    
    # define data and model (mandatory for all tasks; default values will be provided if parameters are omitted)
    parser.add_argument("-d", "--data", action="store", help="Name of the data procurement module (OR DATA LOADER?), located in the 'data' sub-directory. This file must implement a class with the functions load() which loads and returns unprocessed data and the function process() to load processed data and return a DataLoader to be used by PyTorch. The procurer may optionally accept parameters for the household and datetime to load specific data.")
    parser.add_argument("-m", "--model", action="store", help="Name of the (lightning) module defining the model to be used, located in the 'models' sub-directory. . The module must be contained in the given file and the module's class name must have the same name as file name.")

    # additional parameters for prediction; not neccessary for training
    parser.add_argument("--date", action="store", help="Mandatory to perform a prediction, optional for training. Must contain the date and time you want to get the data for.")
    parser.add_argument("--days", action="store", type=int, help="Mandatory to perform a prediction, optional for training. Must contain the amount of days you want to predict, starting from the given date.")
    parser.add_argument("--household", action="store", help="Mandatory to perform a prediction, optional for training. Must contain the ID of the household you want to get the data for.")
    parser.add_argument("--version", action="store", help="Mandatory to perform a prediction, optional for training. Must contain the lightning version number of the directory containting the desired .ckpt file. This file will be used to reconstruct a trained model.")
    
    # additional optional parameters for training; not neccessary for prediction 
    parser.add_argument("--epochs", action="store", type=int, help="The number of epochs the training should run for.")
    parser.add_argument("--tostorage", action="store_true", help="If this argument is given data should be saved to a local storage using the given DataProcurer.")
    parser.add_argument("--fromstorage", action="store_true", help="If this argument is given data should be loaded from a local storage using the given DataProcurer.")
    parser.add_argument("--storereadable", action="store_true", help="If this argument is provided then raw data and processed data will be stored additionally in a readable format, independently from other parameters. This data can not be used as an input ")
    parser.add_argument("--storagename", action="store", help="The name of the text file used to store/retrieve data from/to locally. Must be located within the 'data/storage'-directory. The filename must have the .txt extension and the parameter must be given with no file extension.")

    # define logging behaviour to prevent spamming files on certain systems (e.g. if executed on server)
    parser.add_argument("--logging", action="store", choices=["full", "text", "console", "none"], help="Defines the amount of output generated during training or prediction. 'Console' will generate console outputs, 'text' will additionally save these to a file, 'full' will additionally generate and save images.")
    
    args_space = parser.parse_args()
    processed_args = vars(args_space)

    print()
    print(f"--- Starting new presence prediction process ---")
    print(f"Arguments: {args_space}.")    
    print()

    # --- first sanity check for arguments  ---
    if processed_args["train"] and processed_args["predict"]:
        print("Cannot train and predict at the same time. Only one of these arguments must be provided. Canceling execution.")
        return
    if not processed_args["train"] and not processed_args["predict"]: 
        print("No action was specified. Defaulting to training mode.")
        processed_args["train"] = True
        processed_args["predict"] = False
    if processed_args["predict"]:
        if not["parameters"]:
            print("Since a trained model is needed to perform a prediction, the 'parameters' argument is mandatory but has been omitted. Canceling execution.")
            return
        if not["household"]:
            print("Since a prediction is performed for a specific household, the 'household' argument is mandatory but has been omitted. Canceling execution.")
            return
        if not["datetime"]:
            print("Since a prediction is performed for a specific time, the 'time' argument is mandatory but has been omitted. Canceling execution.")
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
        data_from_storage = processed_args["fromstorage"] if processed_args["fromstorage"] == True else None, 
        data_to_storage = processed_args["tostorage"] if processed_args["tostorage"] == True else None, 
        data_storage_filename = processed_args["storagename"], 
        data_to_readable_file = processed_args["storereadable"],
        version=processed_args["version"],
        epochs = processed_args["epochs"],
        logging_mode = processed_args["logging"],
        household = processed_args["household"], # TODO: move away or mark as optional? Also need to denote exact impact of providing this; will likely just reduce amount of data?
        date = processed_args["date"], # TODO: move away or mark as optional? Also need to denote exact impact of providing this; will likely just reduce amount of data?
        days = processed_args["days"] # TODO: move away or mark as optional? Also need to denote exact impact of providing this; will likely just reduce amount of data?
    )

    if processed_args["train"]: 
        # train the model
        trained_model = new_presence_prediction.train()
        new_presence_prediction.household = "asd"
        new_presence_prediction.date = "2023-09-28"
        new_presence_prediction.days = 1
        new_presence_prediction.predict(print_data=True, use_formatting=True)
        return trained_model
    
    elif processed_args["predict"]:
        # perform the prediction 
        prediction, certainty, expected_result = new_presence_prediction.predict(print_data=True, use_formatting=True)

        # return prediction
        return prediction, certainty, expected_result
    


if __name__ == "__main__":
    main()