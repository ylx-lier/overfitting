import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import os
import glob
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
from sklearn.preprocessing import StandardScaler
from simple_gae import SimpleGraphAutoEncoder

def preprocess_data(df, max_features=100):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    data = df[numeric_cols]
    
    variances = data.var()
    top_features = variances.nlargest(max_features).index
    
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data[top_features])
    
    return data_scaled, top_features, scaler

def train_model_on_csv(csv_path, max_features=100, num_epochs=500):
    df = pd.read_csv(csv_path)
    data_scaled, selected_features, scaler = preprocess_data(df, max_features)
    
    x = torch.tensor(data_scaled, dtype=torch.float32)
    num_nodes = x.size(0)
    
    k = min(10, num_nodes-1)
    adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
    adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
    edge_index = dense_to_sparse(adj)[0]
    
    graph = Data(x=x, edge_index=edge_index)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim = x.size(1)
    gae = SimpleGraphAutoEncoder(input_dim, hidden_channels=128, embedding_dim=64).to(device)
    
    optimizer = optim.Adam(gae.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    graph = graph.to(device)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
    
    for epoch in range(num_epochs):
        gae.train()
        optimizer.zero_grad()
        
        graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
        loss = criterion(reconstructed, graph.x)
        
        loss.backward()
        optimizer.step()
    
    return gae

def train_on_all_csvs(folder_path, max_features=100, num_epochs=500):
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    for csv_path in csv_files:
        print(f"Training on {csv_path}")
        model = train_model_on_csv(csv_path, max_features, num_epochs)
        # Save the model or results as needed

if __name__ == "__main__":
    data_folder = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    output_folder = "/home/featurize/work/ylx/MEA/overfitting"
    
    train_on_all_csvs(data_folder)