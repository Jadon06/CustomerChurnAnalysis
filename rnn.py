import torch.nn as nn
import torch

class ChurnRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_layers):
        super().__init__(ChurnRNN)

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.rnn = nn.RNN(input_size=input_size, 
                          hidden_size=hidden_size, 
                          num_layers=num_layers,
                          batch_first=True)
        
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        
        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        out, hn = self.rnn(x, h0)

        out = out[:, -1, :]

        out = self.fc(out)

        return out
    
    