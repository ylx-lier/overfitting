import os
import glob
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_csv_files(folder_path):
    """Load all CSV files from the specified folder and its subfolders."""
    csv_files = glob.glob(os.path.join(folder_path, '**', '*.csv'), recursive=True)
    return csv_files

def preprocess_data(df, max_features=100):
    """Preprocess data by selecting features with the highest variance and standardizing them."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    data = df[numeric_cols]
    
    variances = data.var()
    top_features = variances.nlargest(max_features).index
    
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data[top_features])
    
    return data_scaled, top_features, scaler

def clean_data(df):
    """Clean the data by handling missing values and removing duplicates."""
    df = df.dropna()
    df = df.drop_duplicates()
    return df

def load_and_preprocess_data(folder_path, max_features=100):
    """Load and preprocess all CSV files in the specified folder."""
    csv_files = load_csv_files(folder_path)
    all_data = []
    
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        df_cleaned = clean_data(df)
        data_scaled, selected_features, scaler = preprocess_data(df_cleaned, max_features)
        all_data.append((data_scaled, selected_features, scaler))
    
    return all_data