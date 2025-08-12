import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, dense_to_sparse
from torch_geometric.nn import global_mean_pool, global_max_pool
import numpy as np
import pandas as pd
import sys
import os
import glob
import random
from pathlib import Path
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import pickle

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder

class RandomFileGraphDataset(torch.utils.data.Dataset):
    """支持随机文件选择的图数据集类"""
    
    def __init__(self, csv_files, scaler, selected_features, k_neighbors=5, chunk_size=1000):
        """
        Args:
            csv_files: CSV文件路径列表（已经是随机选择的）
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
        print("Loading selected files into graph dataset...")
        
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
        
        print(f"Total graphs created from {len(self.csv_files)} files: {len(self.graphs)}")
    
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

def randomly_select_files(folder_path, num_files, random_seed=42):
    """从文件夹中随机选择指定数量的文件"""
    print(f"Randomly selecting {num_files} files from {folder_path}")
    
    # 获取所有CSV文件
    all_csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(all_csv_files)} total CSV files")
    
    if not all_csv_files:
        print("No CSV files found!")
        return []
    
    if num_files >= len(all_csv_files):
        print(f"Requested {num_files} files, but only {len(all_csv_files)} available. Using all files.")
        return all_csv_files
    
    # 设置随机种子以确保可重现性
    random.seed(random_seed)
    selected_files = random.sample(all_csv_files, num_files)
    
    print(f"Successfully selected {len(selected_files)} files:")
    for i, file_path in enumerate(selected_files[:10]):  # 只显示前10个
        print(f"  {i+1}. {os.path.basename(file_path)}")
    if len(selected_files) > 10:
        print(f"  ... and {len(selected_files) - 10} more files")
    
    return selected_files

def prepare_data_for_training(selected_files, max_features=2000):
    """为选定的文件准备训练数据（特征选择和标准化）"""
    print("Preparing data for training...")
    
    # 收集所有数据进行特征选择
    all_data = []
    valid_files = []
    
    print("Loading selected files for feature selection...")
    for csv_path in selected_files:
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
        return None, None, None
    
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
        return None, None, None
    
    selected_features = variances.nlargest(min(max_features, len(variances))).index
    print(f"Selected {len(selected_features)} features")
    
    # 训练scaler
    print("Training scaler...")
    scaler = StandardScaler()
    scaler.fit(combined_data[selected_features])
    
    return scaler, selected_features, valid_files

def create_data_loaders_from_selected_files(selected_files, scaler, selected_features, 
                                          batch_size=32, train_ratio=0.8, k_neighbors=5):
    """从选定文件创建训练和验证数据加载器"""
    
    # 创建完整数据集
    full_dataset = RandomFileGraphDataset(selected_files, scaler, selected_features, k_neighbors)
    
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
    
    print(f"Created data loaders from {len(selected_files)} selected files:")
    print(f"  Total graphs: {total_size}")
    print(f"  Training graphs: {train_size}")
    print(f"  Validation graphs: {val_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    
    return train_loader, val_loader

def train_model_with_random_files(folder_path, num_files, max_features=2000, num_epochs=5000, 
                                batch_size=16, k_neighbors=5, random_seed=42):
    """使用随机选择的文件训练GAE模型"""
    print(f"Training GAE Model with {num_files} randomly selected files")
    print("="*70)
    
    # 步骤1：随机选择文件
    selected_files = randomly_select_files(folder_path, num_files, random_seed)
    if not selected_files:
        return None, None, None, None
    
    # 步骤2：准备训练数据
    scaler, selected_features, valid_files = prepare_data_for_training(selected_files, max_features)
    if scaler is None:
        return None, None, None, None
    
    # 步骤3：创建数据加载器
    train_loader, val_loader = create_data_loaders_from_selected_files(
        valid_files, scaler, selected_features, 
        batch_size=batch_size, k_neighbors=k_neighbors
    )
    
    if train_loader is None:
        return None, None, None, None
    
    # 步骤4：初始化模型
    print("Initializing model...")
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
    
    # 步骤5：训练模型
    print(f"Training model for {num_epochs} epochs...")
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # 训练阶段
        gae.train()
        epoch_train_loss = 0.0
        num_train_batches = 0
        print('1111111111111111111111111111222222222222222222222222222222222222222222')
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # 前向传播
            graph_embedding, reconstructed = gae(batch.x, batch.edge_index, batch.batch)
            loss = criterion(reconstructed, batch.x)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            print('111111111111111111111111111111111111')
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
        if epoch % 500 == 0:
            print(f'Epoch {epoch:4d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}')
    
    print(f"Training completed. Final train loss: {train_losses[-1]:.6f}, Final val loss: {val_losses[-1]:.6f}")
    
    losses_dict = {
        'train_losses': train_losses, 
        'val_losses': val_losses,
        'selected_files': [os.path.basename(f) for f in selected_files],
        'num_files_used': len(selected_files)
    }
    
    return gae, scaler, selected_features, losses_dict

def extract_embeddings_for_all_files(gae, scaler, selected_features, folder_path, pooling='mean'):
    """为文件夹中的所有文件提取embedding（不只是训练文件）"""
    print("Extracting embeddings for all files in the folder...")
    
    # 获取所有文件
    all_csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    file_embeddings = {}
    device = next(gae.parameters()).device
    
    gae.eval()
    with torch.no_grad():
        for csv_path in all_csv_files:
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
                
                # 特征对齐
                data_aligned = pd.DataFrame(index=data.index, columns=selected_features)
                for feature in selected_features:
                    if feature in data.columns:
                        data_aligned[feature] = data[feature]
                    else:
                        data_aligned[feature] = 0
                data_aligned = data_aligned.fillna(0)
                
                # 标准化
                data_scaled = scaler.transform(data_aligned)
                data_scaled = np.nan_to_num(data_scaled, nan=0.0, posinf=0.0, neginf=0.0)
                
                # 构建图
                x = torch.tensor(data_scaled, dtype=torch.float32).to(device)
                
                if x.size(0) == 0:
                    print(f"  Skipping {file_name}: empty data after processing")
                    continue
                
                # 构建K-NN图
                k = min(5, x.size(0) - 1)
                x_numpy = x.cpu().numpy()
                adj_sparse = kneighbors_graph(x_numpy, n_neighbors=k, mode='connectivity')
                adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
                edge_index = dense_to_sparse(adj)[0].to(device)
                
                # 创建batch tensor
                batch = torch.zeros(x.size(0), dtype=torch.long).to(device)
                
                # 获取节点embedding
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
                
            except Exception as e:
                print(f"  Error processing {file_name}: {e}")
                continue
    
    print(f"Successfully extracted embeddings for {len(file_embeddings)} files")
    return file_embeddings

def save_results_with_experiment_info(gae, scaler, selected_features, file_embeddings, 
                                    losses_dict, save_path, experiment_name=None):
    """保存实验结果和详细信息"""
    print("\nSaving Results")
    print("="*30)
    
    # 创建保存目录
    os.makedirs(save_path, exist_ok=True)
    
    # 1. 保存模型
    model_path = os.path.join(save_path, 'gae_model.pth')
    torch.save({
        'model_state_dict': gae.state_dict(),
        'input_dim': gae.encoder[0].in_features,
        'hidden_channels': 128,
        'embedding_dim': 64
    }, model_path)
    print(f"Model saved to: {model_path}")
    
    # 2. 保存scaler和特征
    scaler_path = os.path.join(save_path, 'scaler_and_features.pkl')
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
    loss_df = pd.DataFrame({
        'epoch': range(len(losses_dict['train_losses'])), 
        'train_loss': losses_dict['train_losses'],
        'val_loss': losses_dict['val_losses']
    })
    loss_path = os.path.join(save_path, 'training_losses.csv')
    loss_df.to_csv(loss_path, index=False)
    print(f"Training losses saved to: {loss_path}")
    
    # 5. 保存实验详细信息
    experiment_info = {
        'experiment_name': experiment_name or f"random_{losses_dict['num_files_used']}_files",
        'num_files_used_for_training': losses_dict['num_files_used'],
        'total_files_in_folder': len(file_embeddings),  # 假设提取了所有文件的embedding
        'selected_files': ', '.join(losses_dict['selected_files'][:10]) + ('...' if len(losses_dict['selected_files']) > 10 else ''),
        'num_selected_features': len(selected_features),
        'num_epochs': len(losses_dict['train_losses']),
        'final_train_loss': losses_dict['train_losses'][-1],
        'final_val_loss': losses_dict['val_losses'][-1],
        'embedding_dimension': len(list(file_embeddings.values())[0]) if file_embeddings else 0,
        'num_embeddings_extracted': len(file_embeddings)
    }
    
    # 保存实验信息为JSON格式，方便读取
    import json
    experiment_path = os.path.join(save_path, 'experiment_info.json')
    with open(experiment_path, 'w') as f:
        json.dump(experiment_info, f, indent=2)
    print(f"Experiment info saved to: {experiment_path}")
    
    # 也保存为CSV格式
    exp_df = pd.DataFrame([experiment_info])
    exp_csv_path = os.path.join(save_path, 'experiment_summary.csv')
    exp_df.to_csv(exp_csv_path, index=False)
    print(f"Experiment summary saved to: {exp_csv_path}")

def plot_training_curves_and_save(losses_dict, save_path):
    """绘制并保存训练曲线"""
    plt.figure(figsize=(15, 5))
    
    # 训练和验证损失
    plt.subplot(1, 3, 1)
    train_losses = losses_dict['train_losses']
    val_losses = losses_dict['val_losses']
    
    plt.plot(train_losses, label='Training Loss', alpha=0.7)
    plt.plot(val_losses, label='Validation Loss', alpha=0.7)
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 平滑版本
    plt.subplot(1, 3, 2)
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
    
    # 最后1000个epoch的详细图
    plt.subplot(1, 3, 3)
    if len(train_losses) > 1000:
        plt.plot(train_losses[-1000:], label='Training Loss (Last 1000)', alpha=0.8)
        plt.plot(val_losses[-1000:], label='Validation Loss (Last 1000)', alpha=0.8)
        plt.title('Training Curves (Last 1000 Epochs)')
        plt.xlabel('Epoch (Last 1000)')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    curves_path = os.path.join(save_path, 'training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to: {curves_path}")
    plt.show()

def run_random_file_experiment(folder_path, num_files, save_base_path, experiment_name=None, 
                              max_features=2000, num_epochs=5000, batch_size=16, random_seed=42):
    """运行单个随机文件实验的完整流程"""
    print(f"\n{'='*80}")
    print(f"RUNNING EXPERIMENT: {experiment_name or f'{num_files}_random_files'}")
    print(f"{'='*80}")
    
    # 创建实验专用目录
    exp_name = experiment_name or f"random_{num_files}_files_seed_{random_seed}"
    exp_save_path = os.path.join(save_base_path, exp_name)
    os.makedirs(exp_save_path, exist_ok=True)
    
    # 步骤1：训练模型
    print("\n1. Training GAE model with randomly selected files")
    gae, scaler, selected_features, losses_dict = train_model_with_random_files(
        folder_path=folder_path,
        num_files=num_files,
        max_features=max_features,
        num_epochs=num_epochs,
        batch_size=batch_size,
        k_neighbors=5,
        random_seed=random_seed
    )
    
    if gae is None:
        print("Failed to train GAE model!")
        return None
    
    # 步骤2：提取所有文件的embeddings
    print("\n2. Extracting embeddings for all files")
    file_embeddings = extract_embeddings_for_all_files(
        gae, scaler, selected_features, folder_path, pooling='mean'
    )
    
    if not file_embeddings:
        print("Failed to extract embeddings!")
        return None
    
    # 步骤3：保存结果
    print("\n3. Saving results")
    save_results_with_experiment_info(
        gae, scaler, selected_features, file_embeddings, 
        losses_dict, exp_save_path, experiment_name
    )
    
    # 步骤4：绘制训练曲线
    print("\n4. Plotting training curves")
    plot_training_curves_and_save(losses_dict, exp_save_path)
    
    # 步骤5：实验总结
    print(f"\n{'='*60}")
    print("EXPERIMENT COMPLETED")
    print(f"{'='*60}")
    print(f"Experiment name: {exp_name}")
    print(f"Files used for training: {losses_dict['num_files_used']}")
    print(f"Total files with embeddings: {len(file_embeddings)}")
    print(f"Final training loss: {losses_dict['train_losses'][-1]:.6f}")
    print(f"Final validation loss: {losses_dict['val_losses'][-1]:.6f}")
    print(f"Results saved to: {exp_save_path}")
    
    return {
        'experiment_name': exp_name,
        'gae_model': gae,
        'scaler': scaler,
        'selected_features': selected_features,
        'file_embeddings': file_embeddings,
        'losses_dict': losses_dict,
        'save_path': exp_save_path
    }

def run_multiple_random_experiments(folder_path, file_counts, save_base_path, 
                                  num_runs_per_count=1, **kwargs):
    """运行多个随机文件数量的实验"""
    print(f"\n{'='*80}")
    print("RUNNING MULTIPLE RANDOM FILE EXPERIMENTS")
    print(f"{'='*80}")
    
    all_results = {}
    
    for num_files in file_counts:
        print(f"\n\nTesting with {num_files} files:")
        
        for run_idx in range(num_runs_per_count):
            # 为每次运行使用不同的随机种子
            random_seed = kwargs.get('random_seed', 42) + run_idx
            
            if num_runs_per_count > 1:
                exp_name = f"random_{num_files}_files_run_{run_idx+1}_seed_{random_seed}"
            else:
                exp_name = f"random_{num_files}_files_seed_{random_seed}"
            
            print(f"\n  Run {run_idx+1}/{num_runs_per_count}: {exp_name}")
            
            result = run_random_file_experiment(
                folder_path=folder_path,
                num_files=num_files,
                save_base_path=save_base_path,
                experiment_name=exp_name,
                random_seed=random_seed,
                **kwargs
            )
            
            if result:
                key = f"{num_files}_files_run_{run_idx+1}"
                all_results[key] = result
            else:
                print(f"  Failed: {exp_name}")
    
    # 保存所有实验的汇总
    summary_data = []
    for key, result in all_results.items():
        summary_data.append({
            'experiment_key': key,
            'experiment_name': result['experiment_name'],
            'num_files_used': result['losses_dict']['num_files_used'],
            'total_embeddings': len(result['file_embeddings']),
            'final_train_loss': result['losses_dict']['train_losses'][-1],
            'final_val_loss': result['losses_dict']['val_losses'][-1],
            'embedding_dim': len(list(result['file_embeddings'].values())[0]) if result['file_embeddings'] else 0,
            'num_features': len(result['selected_features']),
            'save_path': result['save_path']
        })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(save_base_path, 'all_experiments_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"\n\nAll experiments summary saved to: {summary_path}")
        
        # 显示汇总统计
        print(f"\n{'='*60}")
        print("EXPERIMENTS SUMMARY")
        print(f"{'='*60}")
        print(summary_df[['experiment_name', 'num_files_used', 'final_train_loss', 'final_val_loss']])
    
    return all_results

# 主函数
if __name__ == "__main__":
    # 配置路径
    folder_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all/GABA_all/day45_GABA"
    save_base_path = "/home/featurize/work/ylx/MEA/overfitting/random_experiments"
    
    # 选项1：运行单个实验（使用10个随机文件）
    print("Option 1: Single experiment with 10 random files")
    single_result = run_random_file_experiment(
        folder_path=folder_path,
        num_files=2,
        save_base_path=save_base_path,
        experiment_name="test_2_files",
        max_features=2000,
        num_epochs=3000,
        batch_size=2,
        random_seed=42
    )
    
    # 选项2：运行多个不同文件数量的实验
    # file_counts = [5, 10, 20, 30]
    # multiple_results = run_multiple_random_experiments(
    #     folder_path=folder_path,
    #     file_counts=file_counts,
    #     save_base_path=save_base_path,
    #     num_runs_per_count=2,  # 每个文件数量运行2次
    #     max_features=2000,
    #     num_epochs=2000,
    #     batch_size=16,
    #     random_seed=42
    # )