import torch

class Time2Vec(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Time2Vec, self).__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim)
        self.periodic = torch.nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return torch.cat((self.linear(x), torch.sin(self.periodic(x))), -1)