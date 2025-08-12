import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleGraphAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_channels, embedding_dim):
        super(SimpleGraphAutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, embedding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, input_dim)
        )

    def forward(self, x, edge_index):
        # Encode the input features
        z = self.encoder(x)
        # Decode the embeddings back to the original space
        reconstructed = self.decoder(z)
        return z, reconstructed

    def loss_function(self, reconstructed, original):
        return F.mse_loss(reconstructed, original)