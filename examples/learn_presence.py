import torch
from packages.model.pew_lstm import Pew_LSTM
import torch.nn as nn
import torch.optim as optim
from packages.utils.paths import DATA_PATH,CHECKPOINT_PATH
from packages.utils.utils import window_view

if torch.cuda.is_available():
    device='cuda'
else:
    device='cpu'

#Load data
data=torch.load(DATA_PATH + '/user_000.pt',map_location=device)
x_input=data['x_input'][158:].nan_to_num()
x_input_additional=data['x_input_additional'][158:].nan_to_num()
y=data['target'][158:].nan_to_num()

TRAIN_PERCENT=80
_,n_days_train= torch.max(torch.cumsum((y != -1.0).sum(axis=1), 0) >= (y != -1.0).sum() * TRAIN_PERCENT / 100, dim=0)

hidden_dim=1
window_size=30
x_train=x_input[:n_days_train]
x_train_add=x_input_additional[:n_days_train]
y_train= y[:n_days_train]
y_train_reshaped=window_view(y_train[...,None], window_size)
target_train=torch.zeros_like(y_train_reshaped[..., 0])
target_train[(y_train_reshaped == 1.0).any(axis=-1)]=1.0
target_train[(y_train_reshaped == -1.0).all(axis=-1)]=-1.0

x_test=x_input[n_days_train:]
x_test_add=x_input_additional[n_days_train:]
y_test= y[n_days_train:]
y_test_reshaped=window_view(y_train[...,None], window_size)
target_test=torch.zeros_like(y_test_reshaped[..., 0])
target_test[(y_test_reshaped == 1.0).any(axis=-1)]=1.0
target_test[(y_test_reshaped == -1.0).all(axis=-1)]=-1.0

lstm = torch.jit.script(Pew_LSTM(in_dim=x_train.shape[-1],hidden_dim=hidden_dim,weather_dim=x_train_add.shape[-1],window_size=window_size).to(device))

optimizer = optim.Adam(lstm.parameters())
loss_fun = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2/10],device=device))

N_episodes=10000
loss_data=torch.zeros(N_episodes)
running_loss = 0.0
batch_size=x_train.shape[0]
for epoch in range(N_episodes): # loop over the dataset multiple times
    print('epoch {}'.format(epoch))
    # zero the parameter gradients
    optimizer.zero_grad()

    # forward + backward + optimize

    pred = lstm(x_train, x_train_add)
    loss=loss_fun(pred[target_train != -1.0], target_train[target_train != -1.0])
    loss.backward()
    optimizer.step()

    loss_data[epoch]=loss.item()
    # print statistics
    running_loss += loss.item()
    if epoch % 10 == 9:
        print('epoch {} - loss {}'.format(epoch,running_loss))
        running_loss = 0.0

    if epoch % 100 == 9:
        torch.save(lstm.state_dict(),CHECKPOINT_PATH+'/lstm_user_000_checkpoint_{}.pt'.format(epoch))


torch.save(lstm.state_dict(),CHECKPOINT_PATH+'/lstm_user_000_checkpoint_final.pt')
torch.save(loss_data,CHECKPOINT_PATH+'/lstm_user_000_loss_data.pt')
print('Finished Training')