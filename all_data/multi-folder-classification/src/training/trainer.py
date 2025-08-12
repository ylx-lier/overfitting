import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import DataLoader
from src.models.classifier import Classifier
from src.models.graph_autoencoder import SimpleGraphAutoEncoder
from src.data.data_loader import load_data
from src.data.preprocessor import preprocess_data
from src.utils.metrics import calculate_metrics

class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.initialize_model()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config['learning_rate'])
        self.criterion = nn.CrossEntropyLoss()

    def initialize_model(self):
        input_dim = self.config['input_dim']
        hidden_channels = self.config['hidden_channels']
        embedding_dim = self.config['embedding_dim']
        
        gae = SimpleGraphAutoEncoder(input_dim, hidden_channels, embedding_dim).to(self.device)
        classifier = Classifier(embedding_dim, self.config['num_classes']).to(self.device)
        
        return nn.Sequential(gae, classifier)

    def train(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for data in train_loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            graph_embedding, _ = self.model[0](data.x, data.edge_index)
            output = self.model[1](graph_embedding)
            loss = self.criterion(output, data.y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        
        return total_loss / len(train_loader)

    def evaluate(self, val_loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data in val_loader:
                data = data.to(self.device)
                graph_embedding, _ = self.model[0](data.x, data.edge_index)
                output = self.model[1](graph_embedding)
                preds = output.argmax(dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(data.y.cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        metrics = calculate_metrics(all_labels, all_preds)
        
        return metrics

    def run(self):
        train_data, val_data = load_data(self.config['data_path'])
        train_loader = DataLoader(train_data, batch_size=self.config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_data, batch_size=self.config['batch_size'], shuffle=False)

        for epoch in range(self.config['num_epochs']):
            train_loss = self.train(train_loader)
            metrics = self.evaluate(val_loader)
            print(f'Epoch {epoch + 1}/{self.config["num_epochs"]}, Loss: {train_loss:.4f}, Metrics: {metrics}')