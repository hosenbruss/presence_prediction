import os
import torch
import pandas as pd
import pytorch_lightning as pl
import numpy as np
from models.LSTM_V1_TS import LSTM_V1_TS
from models.Transformer_V1_masked import Transformer_V1_masked
from data.prediction_test_user_b import prediction_test_user_b

from datetime import date, timedelta
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, TensorDataset

import helpers.logging


pred_date = "2023-09-28"
#pred_date = "2023-08-05"

#ckpt_path = "C:\\MeineSSD\\Dateien\\Masterarbeit\\Code\OfflineV0.1\\training_results\\LSTM_V1_TS\\lightning_logs\\version_61\\checkpoints\\epoch=200-step=602.ckpt"
#torch_save_path = "C:\\MeineSSD\\Dateien\\Masterarbeit\\Code\OfflineV0.1\\training_results\\LSTM_V1_TS\\lightning_logs\\version_61\\checkpoints"

ckpt_path = "C:\\MeineSSD\\Dateien\\Masterarbeit\\Code\\OfflineV0.1\\training_results\\Transformer_V1_masked\\lightning_logs\\version_7\\checkpoints\\epoch=300-step=602.ckpt"
torch_save_path = "C:\\MeineSSD\\Dateien\\Masterarbeit\\Code\\OfflineV0.1\\training_results\\Transformer_V1_masked\\lightning_logs\\version_7\\checkpoints"

model = None
use_lightning = True
if not use_lightning:
    model = LSTM_V1_TS(13, 9, 1)
    model.load_state_dict(torch.load(os.path.join(torch_save_path, "final_torch_states.pth")))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) 
    optimizer.load_state_dict(torch.load(os.path.join(torch_save_path, "final_torch_optimizer.pth")))

    model.configure_optimizers(optimizer)

    #model.optimizer = optimizer # invalid syntax

else:
    #model = LSTM_V1_TS.load_from_checkpoint(ckpt_path)
    model = Transformer_V1_masked.load_from_checkpoint(ckpt_path)




#if version == None:
#    raise ValueError("No version has been provided and no trained model could be loaded.")

print("Starting Prediction")
#print(f"Predicting starting from {date}.")
#print(f"Predicting the next {days} days.")
data_procurer = prediction_test_user_b(
    logger = helpers.logging.logger("CONSOLE"),
    from_storage = True,
    to_storage = False,
    storage_file = "testdata_V3_b",
    store_readable = False
) 

datasets = data_procurer.load("None", pred_date, 1)

input_tensors = None
label_tensor = None
try:
    input_tensors = datasets[0].tensors[0:-1]
    label_tensor = datasets[0].tensors[-1] if len(datasets[0].tensors[-1]) > 0 else None
except:
    raise ValueError("The data procured is invalid.")

shape_string = ""
for input_tensor in input_tensors:
    shape_string += str(input_tensor.shape) + ", "
shape_string = shape_string[0:-2]

print(f"Performing prediction on dataset of shape {shape_string}. ")

# disable randomness, dropout, etc...
model.eval()
model.freeze()


results = None 

# TODO Test predictions immediatly after training?
# TODO Why is there no logging?
# TODO https://discuss.pytorch.org/t/inconsistent-results-when-printing-variables/111902/19 update pytorch?
# TODO use scilearn metrics


# predict with the model

#prediction_trainer = pl.Trainer()

prediction_dataLoader0 = DataLoader(datasets[0], batch_size=32, shuffle=False, num_workers=0)
#prediction_dataLoader1 = DataLoader(TensorDataset(input_tensors[0]), batch_size=32, shuffle=False, num_workers=0)
#prediction_dataLoader2 = DataLoader(TensorDataset(input_tensors[1]), batch_size=32, shuffle=False, num_workers=0)

#print(datasets[0].tensors)

#results = torch.concat(prediction_trainer.predict(model, dataloaders=prediction_dataLoader0))
#results = pl.Trainer().predict(model, dataloaders=[prediction_dataLoader1, prediction_dataLoader2], ckpt_path=ckpt_path)
results = pl.Trainer().predict(model, dataloaders=prediction_dataLoader0, ckpt_path=ckpt_path)
results = torch.concat(results)
#results = model(datasets[0].tensors)
if results.size(1) != 72:
    results = results.view(-1, 72)

#if len(input_tensors) == 1: results = model(input_tensors[0]) 
#elif len(input_tensors) == 2: results = model(input_tensors[0], input_tensors[1]) 
#elif len(input_tensors) == 3: results = model(input_tensors[0], input_tensors[1], input_tensors[2]) 
# TODO: what happens, if input shape does not match the shape the model is trained on?
print_data = True
use_formatting = True
if print_data:
    # optionally get pretty formatting for output
    start_date = str(pred_date) + " 06:00:00"
    end_date = str(pred_date) + " 23:55:00" # str(datetime.date.fromisoformat(processed_args["date"]) + datetime.timedelta(days=int(processed_args["days"]))) + ' 23:59:00'
    data_headers = pd.date_range(start=start_date, end=end_date, freq='15T').strftime('%H:%M')
    #data_headers = pd.timedelta_range(start=datetime.timedelta(hours=6), end=datetime.timedelta(hours=23, minutes=45), freq='15T').delta.abs().components[0]#strftime('%H:%M')
    

    has_labels = False
    if label_tensor is not None and len(label_tensor) > 0: 
        if results.shape != label_tensor.shape:
            print("Model results do not match provided label data. Results can not be verified.")
        elif len(label_tensor[~label_tensor.isnan()]) == 0:
            print("No Label Data has been provided, so results can not be verified.")
        else:
            has_labels = True
            print("Label data has been provided.")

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
        print(f"Result {index}, date {date.fromisoformat(pred_date) - timedelta(days=day_count - index)}:")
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

                print(log_string)
                total_predictions += 1
        # otherwise just print output tensors
        else:    
            print(str(result))

    if has_labels:
        precision = round(100 * true_positives/(false_positives + true_positives), 3) if (false_positives + true_positives) > 0 else 0
        accuracy = round(100 * overlap_home/(total_predictions - nan_labels), 3) if (total_predictions - nan_labels > 0) else 0
        differences = (results - label_tensor)
        average_difference = torch.mean(torch.abs(differences.nan_to_num()))
        print("Overall result:")
        print(f"Average difference between label data and prediction: {average_difference}")
        print(f"Model predicted that user would be home {guessed_home} times.")
        print(f"User was actually home {was_home} times.")
        print(f"Correct positive predictions: {true_positives}, {precision}% precision.")
        print(f"Correct positive and negative predictions: {overlap_home}, {accuracy}% accuracy.")
