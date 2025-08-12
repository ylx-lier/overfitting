import os

class Config:
    def __init__(self):
        # Data configuration
        self.raw_data_path = os.path.join('data', 'raw')
        self.processed_data_path = os.path.join('data', 'processed')
        
        # Output directories
        self.model_output_path = os.path.join('outputs', 'models')
        self.results_output_path = os.path.join('outputs', 'results')
        self.plots_output_path = os.path.join('outputs', 'plots')
        
        # Model parameters
        self.embedding_dim = 64
        self.hidden_channels = 128
        
        # Training parameters
        self.num_epochs = 5000
        self.batch_size = 32
        self.learning_rate = 0.001
        
        # Feature selection
        self.max_features = 100
        
        # Device configuration
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'