import os
import torch
import matplotlib.pyplot as plt
import yaml

def save_model(model, path):
    """Saves the trained model to the specified path."""
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

def load_config(config_path):
    """Loads the training configuration from a YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def create_plot(data, title, xlabel, ylabel, save_path):
    """Generates and saves a plot."""
    plt.figure()
    plt.plot(data)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to {save_path}")

def ensure_directory_exists(directory):
    """Ensures that the specified directory exists, creating it if necessary."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Directory created: {directory}")