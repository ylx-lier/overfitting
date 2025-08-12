# Multi CSV Training Project

This project is designed to facilitate the training of machine learning models on multiple CSV files located in various folders. The primary focus is on preprocessing the data, training the model, and analyzing the results. Below is an overview of the project's structure and usage.

## Project Structure

```
multi-csv-training-project
├── notebooks
│   ├── multi_folder_training.ipynb  # Jupyter Notebook for training models on CSV files
│   └── data_analysis.ipynb           # Jupyter Notebook for analyzing training results
├── src
│   ├── data_processing.py             # Script for data preprocessing
│   ├── model_training.py              # Script for model training
│   └── utils.py                       # Utility functions for the project
├── config
│   └── training_config.yaml           # Configuration file for training parameters
├── output
│   ├── models                         # Directory for storing trained models
│   ├── plots                          # Directory for saving visualizations
│   └── results                        # Directory for storing training results
├── requirements.txt                   # List of required Python packages
└── README.md                          # Documentation for the project
```

## Setup Instructions

1. **Clone the Repository**: 
   Clone this repository to your local machine using:
   ```
   git clone <repository-url>
   ```

2. **Install Dependencies**: 
   Navigate to the project directory and install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. **Configuration**: 
   Modify the `config/training_config.yaml` file to set your desired training parameters, such as learning rate, number of epochs, and paths for input and output data.

## Usage

- **Training the Model**: 
  Open the `notebooks/multi_folder_training.ipynb` Jupyter Notebook to preprocess the data, train the model on all CSV files located in `/home/featurize/work/ylx/MEA/data/calcium_data_all`, and save the output in the `/home/featurize/work/ylx/MEA/overfitting` directory.

- **Analyzing Results**: 
  Use the `notebooks/data_analysis.ipynb` Jupyter Notebook to visualize and analyze the performance metrics of the trained models.

## Output

The results of the training process, including trained models, plots, and performance metrics, will be saved in the `output` directory. 

- **Models**: Stored in `output/models`
- **Plots**: Stored in `output/plots`
- **Results**: Stored in `output/results`

## Contributing

Contributions to this project are welcome. Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.