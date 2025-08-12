import os
import glob
import pandas as pd
import torch
from src.data.data_loader import load_data_from_folders
from src.data.preprocessor import preprocess_data
from src.models.graph_autoencoder import SimpleGraphAutoEncoder
from src.models.classifier import Classifier
from src.training.trainer import Trainer
from src.training.evaluator import evaluate_model
from src.config.config import Config

def main():
    # Load configuration
    config = Config()

    # Load data from multiple folders
    print("Loading data...")
    data = load_data_from_folders(config.data_folder)
    
    # Preprocess data
    print("Preprocessing data...")
    data_scaled, selected_features, scaler = preprocess_data(data, max_features=config.max_features)

    # Create graph autoencoder model
    input_dim = data_scaled.shape[1]
    gae = SimpleGraphAutoEncoder(input_dim, hidden_channels=config.hidden_channels, embedding_dim=config.embedding_dim)

    # Create classifier model
    classifier = Classifier(embedding_dim=config.embedding_dim, num_classes=config.num_classes)

    # Initialize trainer
    trainer = Trainer(model=classifier, optimizer=config.optimizer, criterion=config.criterion)

    # Train the model
    print("Training the model...")
    trainer.train(data_scaled, config.num_epochs)

    # Evaluate the model
    print("Evaluating the model...")
    evaluation_results = evaluate_model(classifier, data_scaled)

    # Save results
    results_path = os.path.join(config.output_folder, 'results')
    os.makedirs(results_path, exist_ok=True)
    evaluation_results.to_csv(os.path.join(results_path, 'evaluation_results.csv'), index=False)
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()