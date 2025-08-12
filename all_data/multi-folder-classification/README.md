# Multi-Folder Classification Project

This project implements a multi-folder classification system using graph autoencoders and classification models. The goal is to train a model on data collected from multiple folders, allowing for effective classification tasks.

## Project Structure

```
multi-folder-classification
├── src
│   ├── main.py                # Entry point for the application
│   ├── data
│   │   ├── __init__.py        # Marks the data directory as a package
│   │   ├── data_loader.py      # Functions to load data from multiple folders
│   │   └── preprocessor.py      # Functions for data preprocessing
│   ├── models
│   │   ├── __init__.py        # Marks the models directory as a package
│   │   ├── graph_autoencoder.py # Defines the graph autoencoder model
│   │   └── classifier.py       # Defines the classification model
│   ├── training
│   │   ├── __init__.py        # Marks the training directory as a package
│   │   ├── trainer.py          # Manages the training loop
│   │   └── evaluator.py        # Evaluates model performance
│   ├── utils
│   │   ├── __init__.py        # Marks the utils directory as a package
│   │   ├── visualization.py     # Functions for visualizing metrics and results
│   │   └── metrics.py          # Functions for calculating evaluation metrics
│   └── config
│       ├── __init__.py        # Marks the config directory as a package
│       └── config.py          # Configuration settings for the project
├── data
│   └── raw                     # Directory for storing raw data files
├── outputs
│   ├── models                  # Directory for saving trained model files
│   ├── results                 # Directory for saving evaluation results
│   └── plots                   # Directory for saving visualizations
├── requirements.txt            # Lists the dependencies required for the project
└── README.md                   # Documentation for the project
```

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd multi-folder-classification
   ```

2. **Install dependencies**:
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your data**:
   Place your raw data files in the `data/raw` directory, organized in multiple folders as needed.

4. **Run the application**:
   Execute the main script to start the training and classification process:
   ```bash
   python src/main.py
   ```

## Usage

- The `src/main.py` file orchestrates the entire workflow, including data loading, preprocessing, model training, and evaluation.
- The `src/data/data_loader.py` handles loading CSV files from multiple folders.
- The `src/data/preprocessor.py` includes functions for normalizing and selecting features from the data.
- The `src/models/graph_autoencoder.py` and `src/models/classifier.py` define the models used for data reconstruction and classification, respectively.
- The `src/training/trainer.py` manages the training loop, while `src/training/evaluator.py` evaluates the model's performance.
- Visualization and metrics functions are provided in the `src/utils` directory.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.