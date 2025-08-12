import os
import glob
import pandas as pd

def load_data_from_folders(folder_paths):
    """Load data from multiple folders containing CSV files."""
    all_data = []
    
    for folder_path in folder_paths:
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                all_data.append(df)
                print(f"Loaded data from {csv_file}, shape: {df.shape}")
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
    
    if all_data:
        combined_data = pd.concat(all_data, ignore_index=True)
        print(f"Combined data shape: {combined_data.shape}")
        return combined_data
    else:
        print("No data loaded.")
        return None

def get_folder_paths(base_path):
    """Get all folder paths from the base directory."""
    return [os.path.join(base_path, folder) for folder in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, folder))]