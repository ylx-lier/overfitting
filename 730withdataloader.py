import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch_geometric.data import Data, DataLoader
from torch_geometric.utils import to_dense_adj, dense_to_sparse
from torch_geometric.nn import global_mean_pool, global_max_pool
import numpy as np
import pandas as pd
import sys
import os
import glob
from pathlib import Path
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder

# ...existing code...

class GraphDataset(torch.utils.data.Dataset):
    """自定义图数据集类，支持批处理和shuffle"""
    
    def __init__(self, csv_files, scaler, selected_features, k_neighbors=5, chunk_size=1000):
        """
        Args:
            csv_files: CSV文件路径列表
            scaler: 训练好的StandardScaler
            selected_features: 选择的特征列表
            k_neighbors: K-NN图的邻居数量
            chunk_size: 每个文件分块的大小（用于大文件）
        """
        self.csv_files = csv_files
        self.scaler = scaler
        self.selected_features = selected_features
        self.k_neighbors = k_neighbors
        self.chunk_size = chunk_size
        self.graphs = []
        self.file_labels = []
        
        self._load_all_graphs()
    
    def _load_all_graphs(self):
        """加载所有CSV文件并转换为图数据"""
        print("Loading all files into graph dataset...")
        
        for file_idx, csv_path in enumerate(self.csv_files):
            file_name = os.path.basename(csv_path)
            
            try:
                df = pd.read_csv(csv_path)
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                
                if len(numeric_cols) == 0:
                    print(f"  Skipping {file_name}: no numeric columns")
                    continue
                
                data = df[numeric_cols]
                
                # 数据清理
                data = data.fillna(data.mean()).fillna(0)
                data = data.replace([np.inf, -np.inf], 0)
                
                # 特征对齐和标准化
                data_aligned = self._align_features(data)
                data_scaled = self.scaler.transform(data_aligned)
                data_scaled = np.nan_to_num(data_scaled, nan=0.0, posinf=0.0, neginf=0.0)
                
                # 如果数据太大，分块处理
                if len(data_scaled) > self.chunk_size:
                    chunks = [data_scaled[i:i+self.chunk_size] 
                             for i in range(0, len(data_scaled), self.chunk_size)]
                else:
                    chunks = [data_scaled]
                
                # 为每个块创建图
                for chunk_idx, chunk in enumerate(chunks):
                    if len(chunk) < 2:
                        continue
                    
                    graph = self._create_graph(chunk)
                    if graph is not None:
                        self.graphs.append(graph)
                        self.file_labels.append(f"{file_name}_chunk_{chunk_idx}")
                
                print(f"  Loaded {file_name}: created {len(chunks)} graph(s)")
                
            except Exception as e:
                print(f"  Error loading {file_name}: {e}")
                continue
        
        print(f"Total graphs created: {len(self.graphs)}")
    
    def _align_features(self, data):
        """对齐特征，处理缺失特征"""
        data_aligned = pd.DataFrame(index=data.index, columns=self.selected_features)
        for feature in self.selected_features:
            if feature in data.columns:
                data_aligned[feature] = data[feature]
            else:
                data_aligned[feature] = 0
        return data_aligned.fillna(0)
    
    def _create_graph(self, data_scaled):
        """从标准化数据创建图"""
        try:
            x = torch.tensor(data_scaled, dtype=torch.float32)
            
            if x.size(0) < 2:
                return None
            
            # 构建K-NN图
            k = min(self.k_neighbors, x.size(0) - 1)
            x_numpy = x.numpy()
            
            adj_sparse = kneighbors_graph(x_numpy, n_neighbors=k, mode='connectivity')
            adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
            edge_index = dense_to_sparse(adj)[0]
            
            return Data(x=x, edge_index=edge_index)
            
        except Exception as e:
            print(f"    Error creating graph: {e}")
            return None
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx]

def create_data_loaders(csv_files, scaler, selected_features, 
                       batch_size=32, train_ratio=0.8, k_neighbors=5):
    """创建训练和验证数据加载器"""
    
    # 创建完整数据集
    full_dataset = GraphDataset(csv_files, scaler, selected_features, k_neighbors)
    
    if len(full_dataset) == 0:
        print("No valid graphs created!")
        return None, None
    
    # 划分训练集和验证集
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        drop_last=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        drop_last=False,
        num_workers=0
    )
    
    print(f"Created data loaders:")
    print(f"  Total graphs: {total_size}")
    print(f"  Training graphs: {train_size}")
    print(f"  Validation graphs: {val_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    
    return train_loader, val_loader

def train_unified_model_with_dataloader(folder_path, max_features=100, num_epochs=500, 
                                      batch_size=32, k_neighbors=5):
    """使用DataLoader训练统一的GAE模型"""
    print("Training Unified GAE Model with DataLoader")
    print("="*60)
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    
    if not csv_files:
        print("No CSV files found!")
        return None, None, None, None
    
    # 第一步：收集所有数据进行特征选择和scaler拟合
    print("Step 1: Feature selection and scaler fitting...")
    all_data = []
    valid_files = []
    
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                data = df[numeric_cols]
                
                # 数据清理
                data_cleaned = data.copy()
                data_cleaned = data_cleaned.fillna(data_cleaned.mean())
                data_cleaned = data_cleaned.fillna(0)
                data_cleaned = data_cleaned.replace([np.inf, -np.inf], 0)
                
                final_nan_count = data_cleaned.isnull().sum().sum()
                final_inf_count = np.isinf(data_cleaned.values).sum()
                
                if final_nan_count > 0 or final_inf_count > 0:
                    print(f"    Error: Still have {final_nan_count} NaN and {final_inf_count} inf values")
                    continue
                
                all_data.append(data_cleaned)
                valid_files.append(csv_path)
                
        except Exception as e:
            print(f"  Error loading {os.path.basename(csv_path)}: {e}")
    
    if not all_data:
        print("No valid data files found!")
        return None, None, None, None
    
    # 合并数据进行特征选择
    print("Combining data for feature selection...")
    combined_data = pd.concat(all_data, ignore_index=True)
    combined_data = combined_data.fillna(0)
    combined_data = combined_data.replace([np.inf, -np.inf], 0)
    
    # 特征选择
    print("Selecting features...")
    variances = combined_data.var()
    variances = variances.dropna()
    
    if len(variances) == 0:
        print("Error: No valid features!")
        return None, None, None, None
    
    selected_features = variances.nlargest(min(max_features, len(variances))).index
    print(f"Selected {len(selected_features)} features")
    
    # 训练scaler
    print("Training scaler...")
    scaler = StandardScaler()
    scaler.fit(combined_data[selected_features])
    
    # 第二步：创建数据加载器
    print("Step 2: Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        valid_files, scaler, selected_features, 
        batch_size=batch_size, k_neighbors=k_neighbors
    )
    
    if train_loader is None:
        print("Failed to create data loaders!")
        return None, None, None, None
    
    # 第三步：初始化模型
    print("Step 3: Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    input_dim = len(selected_features)
    gae = SimpleGraphAutoEncoder(
        input_dim, 
        hidden_channels=128,
        embedding_dim=64
    ).to(device)
    
    optimizer = optim.Adam(gae.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # 第四步：训练模型
    print(f"Step 4: Training model for {num_epochs} epochs...")
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # 训练阶段
        gae.train()
        epoch_train_loss = 0.0
        num_train_batches = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # 前向传播
            graph_embedding, reconstructed = gae(batch.x, batch.edge_index, batch.batch)
            loss = criterion(reconstructed, batch.x)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
            num_train_batches += 1
        
        avg_train_loss = epoch_train_loss / num_train_batches
        train_losses.append(avg_train_loss)
        
        # 验证阶段
        gae.eval()
        epoch_val_loss = 0.0
        num_val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                graph_embedding, reconstructed = gae(batch.x, batch.edge_index, batch.batch)
                loss = criterion(reconstructed, batch.x)
                
                epoch_val_loss += loss.item()
                num_val_batches += 1
        
        avg_val_loss = epoch_val_loss / num_val_batches if num_val_batches > 0 else 0.0
        val_losses.append(avg_val_loss)
        
        # 打印进度
        if epoch % 100 == 0:
            print(f'Epoch {epoch:4d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}')
    
    print(f"Training completed. Final train loss: {train_losses[-1]:.6f}, Final val loss: {val_losses[-1]:.6f}")
    
    return gae, scaler, selected_features, {'train_losses': train_losses, 'val_losses': val_losses}

def plot_training_curves(losses_dict, save_path=None):
    """绘制训练和验证损失曲线"""
    plt.figure(figsize=(12, 6))
    
    # 训练损失
    plt.subplot(1, 2, 1)
    train_losses = losses_dict['train_losses']
    val_losses = losses_dict['val_losses']
    
    plt.plot(train_losses, label='Training Loss', alpha=0.7)
    plt.plot(val_losses, label='Validation Loss', alpha=0.7)
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 训练损失（平滑版本）
    plt.subplot(1, 2, 2)
    if len(train_losses) > 10:
        window_size = max(len(train_losses) // 20, 1)
        train_smooth = pd.Series(train_losses).rolling(window=window_size).mean()
        val_smooth = pd.Series(val_losses).rolling(window=window_size).mean()
        
        plt.plot(train_smooth, label='Training Loss (Smoothed)', linewidth=2)
        plt.plot(val_smooth, label='Validation Loss (Smoothed)', linewidth=2)
        plt.title('Smoothed Training Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    
    plt.show()

def run_unified_gae_pipeline_with_dataloader():
    """使用DataLoader运行统一GAE训练和embedding提取的完整流程"""
    print("Running Unified GAE Pipeline with DataLoader")
    print("="*60)
    
    # 配置路径和参数
    folder_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all/GABA_all/day45_GABA"
    save_path = "/home/featurize/work/ylx/MEA/overfitting/"
    
    # 步骤1: 数据质量检查
    print("\nStep 1: Data Quality Check")
    check_data_quality(folder_path)
    
    # 步骤2: 使用DataLoader训练统一GAE模型
    print("\nStep 2: Training Unified GAE Model with DataLoader")
    gae, scaler, selected_features, losses_dict = train_unified_model_with_dataloader(
        folder_path, 
        max_features=2000, 
        num_epochs=10000,
        batch_size=16,  # 根据你的内存调整
        k_neighbors=5
    )
    
    if gae is None:
        print("Failed to train GAE model!")
        return None
    
    # 步骤3: 提取文件级别的embedding
    print("\nStep 3: Extracting File-level Embeddings")
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    file_embeddings = extract_file_embeddings(
        gae, scaler, selected_features, csv_files, pooling='mean'
    )
    
    if not file_embeddings:
        print("Failed to extract embeddings!")
        return None
    
    # 步骤4: 分析embeddings
    print("\nStep 4: Analyzing Embeddings")
    analyze_embeddings(file_embeddings)
    
    # 步骤5: 创建可视化
    print("\nStep 5: Creating Visualizations")
    
    # 可视化embedding分布
    embedding_viz_path = os.path.join(save_path, 'embedding_visualization.png')
    visualize_embeddings(file_embeddings, embedding_viz_path)
    
    # 绘制训练曲线
    curves_viz_path = os.path.join(save_path, 'training_curves.png')
    plot_training_curves(losses_dict, curves_viz_path)
    
    # 步骤6: 保存所有结果
    print("\nStep 6: Saving Results")
    # 为了兼容原来的保存函数，提取训练损失
    training_losses = losses_dict['train_losses']
    save_results(gae, scaler, selected_features, file_embeddings, training_losses, save_path)
    
    # 额外保存验证损失
    val_loss_df = pd.DataFrame({
        'epoch': range(len(losses_dict['val_losses'])), 
        'val_loss': losses_dict['val_losses']
    })
    val_loss_path = os.path.join(save_path, 'validation_losses.csv')
    val_loss_df.to_csv(val_loss_path, index=False)
    
    # 最终总结
    print("\n" + "="*60)
    print("UNIFIED GAE PIPELINE WITH DATALOADER COMPLETED")
    print("="*60)
    print(f"Total files processed: {len(csv_files)}")
    print(f"Valid embeddings extracted: {len(file_embeddings)}")
    print(f"Embedding dimension: {len(list(file_embeddings.values())[0]) if file_embeddings else 0}")
    print(f"Selected features: {len(selected_features)}")
    print(f"Final training loss: {training_losses[-1]:.6f}")
    print(f"Final validation loss: {losses_dict['val_losses'][-1]:.6f}")
    print(f"Results saved to: {save_path}")
    
    return {
        'gae_model': gae,
        'scaler': scaler,
        'selected_features': selected_features,
        'file_embeddings': file_embeddings,
        'losses_dict': losses_dict,
        'config': {
            'folder_path': folder_path,
            'save_path': save_path,
            'total_files': len(csv_files),
            'valid_embeddings': len(file_embeddings)
        }
    }
def train_unified_model(folder_path, max_features=100, num_epochs=500):
    """训练统一的GAE模型，使用所有文件的数据"""
    print("Training Unified GAE Model on All Files")
    print("="*60)
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    
    if not csv_files:
        print("No CSV files found!")
        return None, None, None, None
    
    # 收集所有数据进行特征选择
    all_data = []
    valid_files = []
    
    print("Loading all files...")
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                data = df[numeric_cols]
                
                # 详细的NaN检查
                nan_count = data.isnull().sum().sum()
                if nan_count > 0:
                    print(f"  Warning: {os.path.basename(csv_path)} has {nan_count} NaN values")
                    
                    # 显示哪些列有NaN
                    nan_cols = data.isnull().sum()
                    nan_cols = nan_cols[nan_cols > 0]
                    if len(nan_cols) > 0:
                        print(f"    Columns with NaN: {dict(nan_cols.head(3))}")
                
                # 处理NaN值 - 多种策略
                data_cleaned = data.copy()
                
                # 1. 首先用列均值填充
                data_cleaned = data_cleaned.fillna(data_cleaned.mean())
                
                # 2. 如果还有NaN（比如整列都是NaN），用0填充
                data_cleaned = data_cleaned.fillna(0)
                
                # 3. 检查是否还有无穷大值
                inf_count = np.isinf(data_cleaned.values).sum()
                if inf_count > 0:
                    print(f"    Warning: {os.path.basename(csv_path)} has {inf_count} infinite values")
                    data_cleaned = data_cleaned.replace([np.inf, -np.inf], 0)
                
                # 4. 最终检查
                final_nan_count = data_cleaned.isnull().sum().sum()
                final_inf_count = np.isinf(data_cleaned.values).sum()
                
                if final_nan_count > 0 or final_inf_count > 0:
                    print(f"    Error: Still have {final_nan_count} NaN and {final_inf_count} inf values after cleaning")
                    continue
                
                all_data.append(data_cleaned)
                valid_files.append(csv_path)
                print(f"  Loaded: {os.path.basename(csv_path)} - Shape: {data_cleaned.shape}")
                
        except Exception as e:
            print(f"  Error loading {os.path.basename(csv_path)}: {e}")
    
    if not all_data:
        print("No valid data files found!")
        return None, None, None, None
    
    # 合并所有数据进行特征选择
    print("\nCombining data...")
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Combined data shape: {combined_data.shape}")
    
    # 再次检查合并后的数据
    print("Final data quality check...")
    nan_count = combined_data.isnull().sum().sum()
    inf_count = np.isinf(combined_data.values).sum()
    
    if nan_count > 0:
        print(f"Combined data still has {nan_count} NaN values")
        combined_data = combined_data.fillna(0)
        print("Filled remaining NaN with 0")
    
    if inf_count > 0:
        print(f"Combined data has {inf_count} infinite values")
        combined_data = combined_data.replace([np.inf, -np.inf], 0)
        print("Replaced infinite values with 0")
    
    # 选择全局最佳特征
    print("Selecting features...")
    try:
        variances = combined_data.var()
        
        # 检查方差计算结果
        if variances.isnull().any():
            print("Warning: Some variances are NaN, removing these features")
            variances = variances.dropna()
        
        if len(variances) == 0:
            print("Error: No valid features with computable variance!")
            return None, None, None, None
        
        top_features = variances.nlargest(min(max_features, len(variances))).index
        print(f"Selected {len(top_features)} features based on global variance")
        
    except Exception as e:
        print(f"Error in feature selection: {e}")
        return None, None, None, None
    
    # 使用合并数据训练标准化器
    print("Standardizing data...")
    try:
        scaler = StandardScaler()
        combined_scaled = scaler.fit_transform(combined_data[top_features])
        
        # 检查标准化后的数据
        if np.isnan(combined_scaled).any():
            print("Error: NaN detected after standardization!")
            combined_scaled = np.nan_to_num(combined_scaled, nan=0.0, posinf=0.0, neginf=0.0)
            print("Cleaned NaN/inf after standardization")
        
    except Exception as e:
        print(f"Error in standardization: {e}")
        return None, None, None, None
    
    # 创建图数据用于训练
    print("Creating graph data...")
    x = torch.tensor(combined_scaled, dtype=torch.float32)
    
    # 最终检查tensor
    if torch.isnan(x).any():
        print("Error: NaN detected in final tensor!")
        x = torch.nan_to_num(x, nan=0.0)
        print("Cleaned tensor NaN values")
    
    if torch.isinf(x).any():
        print("Error: Inf detected in final tensor!")
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        print("Cleaned tensor inf values")
    
    num_nodes = x.size(0)
    print(f"Final tensor shape: {x.shape}")
    
    # 创建K-NN图
    k = min(5, num_nodes-1)
    print(f"Building K-NN graph with k={k}...")
    
    try:
        # 确保数据是有限的
        x_numpy = x.numpy()
        if not np.isfinite(x_numpy).all():
            print("Warning: Non-finite values detected, cleaning...")
            x_numpy = np.nan_to_num(x_numpy, nan=0.0, posinf=0.0, neginf=0.0)
            x = torch.tensor(x_numpy, dtype=torch.float32)
        
        adj_sparse = kneighbors_graph(x_numpy, n_neighbors=k, mode='connectivity')
        adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
        edge_index = dense_to_sparse(adj)[0]
        
    except Exception as e:
        print(f"Error building K-NN graph: {e}")
        return None, None, None, None
    
    graph = Data(x=x, edge_index=edge_index)
    
    # 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    input_dim = x.size(1)
    gae = SimpleGraphAutoEncoder(
        input_dim, 
        hidden_channels=128,
        embedding_dim=64
    ).to(device)
    
    optimizer = optim.Adam(gae.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # 训练统一模型
    graph = graph.to(device)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
    
    losses = []
    print(f"\nTraining unified GAE for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        gae.train()
        optimizer.zero_grad()
        
        graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
        loss = criterion(reconstructed, graph.x)
        
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        
        if epoch % 100 == 0:
            print(f'Epoch {epoch:4d} | Loss: {loss.item():.6f}')
    
    print(f"GAE training completed. Final loss: {losses[-1]:.6f}")
    
    return gae, scaler, top_features, losses

def align_features(data, selected_features):
    """对齐特征，处理缺失特征"""
    data_aligned = pd.DataFrame(index=data.index, columns=selected_features)
    for feature in selected_features:
        if feature in data.columns:
            data_aligned[feature] = data[feature]
        else:
            data_aligned[feature] = 0  # 缺失特征用0填充
    return data_aligned.fillna(0)

def build_knn_graph(x, k=5):
    """为单个数据构建K-NN图"""
    num_nodes = x.size(0)
    k = min(k, num_nodes-1)
    
    # 确保输入数据是有限的
    x_numpy = x.numpy()
    if not np.isfinite(x_numpy).all():
        x_numpy = np.nan_to_num(x_numpy, nan=0.0, posinf=0.0, neginf=0.0)
    
    adj_sparse = kneighbors_graph(x_numpy, n_neighbors=k, mode='connectivity')
    adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
    edge_index = dense_to_sparse(adj)[0]
    
    return edge_index

def extract_file_embeddings(gae, scaler, selected_features, csv_files, pooling='mean'):
    """为每个文件生成图级别的embedding"""
    print("Extracting file-level embeddings...")
    
    file_embeddings = {}
    device = next(gae.parameters()).device
    
    gae.eval()
    with torch.no_grad():
        for csv_path in csv_files:
            file_name = os.path.basename(csv_path)
            
            try:
                # 加载单个文件数据
                df = pd.read_csv(csv_path)
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                
                if len(numeric_cols) == 0:
                    print(f"  Skipping {file_name}: no numeric columns")
                    continue
                
                data = df[numeric_cols]
                
                # 数据清理
                data = data.fillna(data.mean()).fillna(0)
                data = data.replace([np.inf, -np.inf], 0)
                
                # 使用统一的特征和标准化
                data_aligned = align_features(data, selected_features)
                data_scaled = scaler.transform(data_aligned)
                
                # 确保标准化后的数据是有限的
                data_scaled = np.nan_to_num(data_scaled, nan=0.0, posinf=0.0, neginf=0.0)
                
                # 为单个文件构建图
                x = torch.tensor(data_scaled, dtype=torch.float32).to(device)
                
                if x.size(0) == 0:
                    print(f"  Skipping {file_name}: empty data after processing")
                    continue
                
                edge_index = build_knn_graph(x.cpu()).to(device)
                
                # 创建batch tensor - 修复关键问题
                batch = torch.zeros(x.size(0), dtype=torch.long).to(device)
                
                # 获取节点embedding - 添加batch参数
                node_embeddings, _ = gae.encode(x, edge_index, batch)
                
                # 聚合节点embedding得到图embedding
                if pooling == 'mean':
                    graph_embedding = torch.mean(node_embeddings, dim=0)
                elif pooling == 'max':
                    graph_embedding = torch.max(node_embeddings, dim=0)[0]
                elif pooling == 'sum':
                    graph_embedding = torch.sum(node_embeddings, dim=0)
                else:
                    graph_embedding = torch.mean(node_embeddings, dim=0)
                
                file_embeddings[file_name] = graph_embedding.cpu().numpy()
                print(f"  Extracted embedding for {file_name}: shape {graph_embedding.shape}")
                
            except Exception as e:
                print(f"  Error processing {file_name}: {e}")
                continue
    
    return file_embeddings


def visualize_embeddings(file_embeddings, save_path=None):
    """可视化文件embedding的分布"""
    if len(file_embeddings) == 0:
        print("No embeddings to visualize!")
        return
    
    # 准备数据
    embeddings = np.array(list(file_embeddings.values()))
    file_names = list(file_embeddings.keys())
    
    print(f"Visualizing {len(embeddings)} file embeddings with dimension {embeddings.shape[1]}")
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. PCA可视化
    pca = PCA(n_components=2)
    embeddings_pca = pca.fit_transform(embeddings)
    
    axes[0, 0].scatter(embeddings_pca[:, 0], embeddings_pca[:, 1], alpha=0.7, s=60)
    axes[0, 0].set_title('PCA Visualization of File Embeddings')
    axes[0, 0].set_xlabel(f'PC1 (explained variance: {pca.explained_variance_ratio_[0]:.2f})')
    axes[0, 0].set_ylabel(f'PC2 (explained variance: {pca.explained_variance_ratio_[1]:.2f})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. t-SNE可视化
    if len(embeddings) > 1:
        perplexity = min(30, len(embeddings)-1)
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        embeddings_tsne = tsne.fit_transform(embeddings)
        
        axes[0, 1].scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], alpha=0.7, s=60)
        axes[0, 1].set_title('t-SNE Visualization of File Embeddings')
        axes[0, 1].set_xlabel('t-SNE 1')
        axes[0, 1].set_ylabel('t-SNE 2')
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, 'Need more than 1 sample for t-SNE', 
                       ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('t-SNE Visualization (Not Available)')
    
    # 3. 特征维度的分布
    feature_means = np.mean(embeddings, axis=0)
    feature_stds = np.std(embeddings, axis=0)
    
    axes[1, 0].bar(range(len(feature_means)), feature_means, alpha=0.7)
    axes[1, 0].set_title('Mean Values Across Embedding Dimensions')
    axes[1, 0].set_xlabel('Embedding Dimension')
    axes[1, 0].set_ylabel('Mean Value')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 特征维度的标准差
    axes[1, 1].bar(range(len(feature_stds)), feature_stds, alpha=0.7, color='orange')
    axes[1, 1].set_title('Standard Deviation Across Embedding Dimensions')
    axes[1, 1].set_xlabel('Embedding Dimension')
    axes[1, 1].set_ylabel('Standard Deviation')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Embedding visualization saved to: {save_path}")
    
    plt.show()

def plot_training_loss(losses, save_path=None):
    """绘制训练损失曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(losses, alpha=0.7)
    plt.title('GAE Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    # 添加平滑曲线
    if len(losses) > 10:
        window_size = len(losses) // 10
        smoothed = pd.Series(losses).rolling(window=window_size).mean()
        plt.plot(smoothed, color='red', linewidth=2, label='Smoothed')
        plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training loss plot saved to: {save_path}")
    
    plt.show()

def analyze_embeddings(file_embeddings):
    """分析embedding的统计特性"""
    if len(file_embeddings) == 0:
        print("No embeddings to analyze!")
        return
    
    embeddings = np.array(list(file_embeddings.values()))
    file_names = list(file_embeddings.keys())
    
    print("\nEmbedding Analysis")
    print("="*50)
    print(f"Total files: {len(file_names)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    
    # 基本统计
    print(f"\nBasic Statistics:")
    print(f"  Mean: {np.mean(embeddings):.6f}")
    print(f"  Std:  {np.std(embeddings):.6f}")
    print(f"  Min:  {np.min(embeddings):.6f}")
    print(f"  Max:  {np.max(embeddings):.6f}")
    
    # 每个维度的方差
    dim_variances = np.var(embeddings, axis=0)
    print(f"\nDimension Variances:")
    print(f"  Mean variance: {np.mean(dim_variances):.6f}")
    print(f"  Std variance:  {np.std(dim_variances):.6f}")
    print(f"  Min variance:  {np.min(dim_variances):.6f}")
    print(f"  Max variance:  {np.max(dim_variances):.6f}")
    
    # 文件之间的相似性
    from sklearn.metrics.pairwise import cosine_similarity
    similarity_matrix = cosine_similarity(embeddings)
    
    # 去除对角线（自相似性）
    similarity_values = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
    
    print(f"\nFile Similarity (Cosine):")
    print(f"  Mean similarity: {np.mean(similarity_values):.6f}")
    print(f"  Std similarity:  {np.std(similarity_values):.6f}")
    print(f"  Min similarity:  {np.min(similarity_values):.6f}")
    print(f"  Max similarity:  {np.max(similarity_values):.6f}")

def save_results(gae, scaler, selected_features, file_embeddings, losses, save_path):
    """保存所有结果"""
    print("\nSaving Results")
    print("="*30)
    
    # 创建保存目录
    os.makedirs(save_path, exist_ok=True)
    
    # 1. 保存模型
    model_path = os.path.join(save_path, 'unified_gae_model.pth')
    torch.save({
        'model_state_dict': gae.state_dict(),
        'input_dim': gae.encoder[0].in_features,
        'hidden_channels': 128,
        'embedding_dim': 64
    }, model_path)
    print(f"Model saved to: {model_path}")
    
    # 2. 保存scaler和特征
    scaler_path = os.path.join(save_path, 'scaler_and_features.pkl')
    import pickle
    with open(scaler_path, 'wb') as f:
        pickle.dump({
            'scaler': scaler,
            'selected_features': selected_features.tolist()
        }, f)
    print(f"Scaler and features saved to: {scaler_path}")
    
    # 3. 保存embeddings
    embedding_df = pd.DataFrame(file_embeddings).T
    embedding_df.index.name = 'file_name'
    embedding_path = os.path.join(save_path, 'file_embeddings.csv')
    embedding_df.to_csv(embedding_path)
    print(f"File embeddings saved to: {embedding_path}")
    
    # 4. 保存训练损失
    loss_df = pd.DataFrame({'epoch': range(len(losses)), 'loss': losses})
    loss_path = os.path.join(save_path, 'training_losses.csv')
    loss_df.to_csv(loss_path, index=False)
    print(f"Training losses saved to: {loss_path}")
    
    # 5. 保存配置信息
    config = {
        'total_files': len(file_embeddings),
        'embedding_dimension': len(list(file_embeddings.values())[0]) if file_embeddings else 0,
        'num_features': len(selected_features),
        'num_epochs': len(losses),
        'final_loss': losses[-1] if losses else None
    }
    
    config_df = pd.DataFrame([config])
    config_path = os.path.join(save_path, 'experiment_config.csv')
    config_df.to_csv(config_path, index=False)
    print(f"Experiment config saved to: {config_path}")
def check_data_quality(folder_path):
    """检查数据质量，找出有问题的文件和行"""
    print("Data Quality Check")
    print("="*50)
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    for csv_path in csv_files[:3]:  # 只检查前3个文件，避免输出太多
        file_name = os.path.basename(csv_path)
        print(f"\nChecking {file_name}...")
        
        try:
            # 1. 先检查原始文件内容
            print("  Raw file inspection:")
            with open(csv_path, 'r', encoding='utf-8') as f:
                first_few_lines = [f.readline().strip() for _ in range(3)]
                print(f"    First 3 lines:")
                for i, line in enumerate(first_few_lines):
                    print(f"      Line {i}: '{line[:100]}{'...' if len(line) > 100 else ''}'")
            
            # 2. 正确的CSV读取 - 不要加.values
            df = pd.read_csv(csv_path)
            print(f"    DataFrame shape: {df.shape}")
            print(f"    Column names sample: {list(df.columns[:5])}")
            
            # 3. 检查列名问题
            print(f"    Column names have spaces: {any(' ' in col for col in df.columns)}")
            print(f"    Column names have special chars: {any(not col.replace('_', '').replace('.', '').isalnum() for col in df.columns)}")
            
            # 4. 选择数值列
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            print(f"    Numeric columns found: {len(numeric_cols)}")
            
            if len(numeric_cols) == 0:
                print(f"    No numeric columns found - checking data types:")
                print(f"    Data types: {df.dtypes.value_counts().to_dict()}")
                
                # 尝试查看前几个值来诊断
                for col in df.columns[:3]:
                    sample_values = df[col].head().tolist()
                    print(f"    Column '{col}' sample values: {sample_values}")
                continue
            
            # 5. 检查数值数据
            data = df[numeric_cols]
            
            # 检查NaN - 使用DataFrame方法，不是numpy数组
            nan_count = data.isnull().sum().sum()
            print(f"    Total NaN values: {nan_count}")
            
            if nan_count > 0:
                nan_info = data.isnull().sum()
                nan_cols = nan_info[nan_info > 0]
                print(f"    NaN columns ({len(nan_cols)} total):")
                for col, count in nan_cols.head(3).items():
                    print(f"      {col}: {count} NaN values")
            
            # 检查无穷大值
            inf_count = np.isinf(data.values).sum()  # 这里才使用.values
            if inf_count > 0:
                print(f"    Infinite values: {inf_count}")
            
            # 检查数据范围
            print(f"    Data value ranges (first 3 numeric cols):")
            for col in numeric_cols[:3]:
                col_data = data[col]
                print(f"      {col}: min={col_data.min():.6f}, max={col_data.max():.6f}, mean={col_data.mean():.6f}")
            
            # 6. 直接使用.values看看是否有NaN
            values_array = data.values
            print(f"    Values array shape: {values_array.shape}")
            print(f"    Values array dtype: {values_array.dtype}")
            print(f"    NaN in values array: {np.isnan(values_array).sum()}")
            print(f"    Inf in values array: {np.isinf(values_array).sum()}")
            
            # 7. 测试不同的读取方式
            print("  Testing different reading methods:")
            
            # 方法1：严格读取
            df_strict = pd.read_csv(csv_path, 
                                  na_values=[],  # 不识别任何值为NaN
                                  keep_default_na=False)
            numeric_cols_strict = df_strict.select_dtypes(include=[np.number]).columns
            if len(numeric_cols_strict) > 0:
                values_strict = df_strict[numeric_cols_strict].values
                print(f"    Strict reading - NaN count: {np.isnan(values_strict).sum()}")
            else:
                print(f"    Strict reading - No numeric columns")
            
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()

# ...existing code...
if __name__ == "__main__":
    # 使用带DataLoader的版本（支持批处理和shuffle）
    results = run_unified_gae_pipeline_with_dataloader()
