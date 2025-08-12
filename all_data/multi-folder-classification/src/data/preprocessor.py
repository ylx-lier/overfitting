import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

def load_and_preprocess_data(folder_paths, max_features=100):
    """Load and preprocess data from multiple folders."""
    all_data = []
    
    for folder_path in folder_paths:
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            all_data.append(df)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    return preprocess_data(combined_df, max_features)

def preprocess_data(df, max_features=100):
    """Preprocess data by normalizing and selecting features."""
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    data = df[numeric_cols]
    
    # Feature selection based on variance
    selector = VarianceThreshold(threshold=0.1)  # Adjust threshold as needed
    data_selected = selector.fit_transform(data)
    
    # Standardization
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_selected)
    
    # Select top features based on variance
    variances = np.var(data_scaled, axis=0)
    top_features_indices = np.argsort(variances)[-max_features:]
    data_final = data_scaled[:, top_features_indices]
    
    return data_final, top_features_indices, scaler