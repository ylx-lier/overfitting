import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch_geometric.data import Data, DataLoader
from torch_geometric.utils import to_dense_adj, dense_to_sparse
import numpy as np
import pandas as pd
import sys
import os
import glob
from pathlib import Path
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime
import traceback
import time

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder

class FolderBasedTrainer:
    """基于文件夹的训练器 - 每个文件夹训练一个模型"""
    
    def __init__(self, root_path, max_features_ratio=1.0, max_features_limit=None, 
                 num_epochs=5000, batch_size=8, save_plots=True, early_stopping_patience=200):
        self.root_path = root_path
        self.max_features_ratio = max_features_ratio
        self.max_features_limit = max_features_limit
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.save_plots = save_plots
        self.early_stopping_patience = early_stopping_patience
        self.results = {}
        self.global_summary = {}
        self.models = {}  # 存储训练好的模型
        
    def find_directories_with_csv(self):
        """递归查找包含CSV文件的目录"""
        csv_directories = []
        
        for root, dirs, files in os.walk(self.root_path):
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                rel_path = os.path.relpath(root, self.root_path)
                csv_directories.append({
                    'path': root,
                    'relative_path': rel_path,
                    'csv_count': len(csv_files),
                    'csv_files': csv_files
                })
                
        print(f"Found {len(csv_directories)} directories with CSV files:")
        for dir_info in csv_directories:
            print(f"  {dir_info['relative_path']}: {dir_info['csv_count']} CSV files")
            
        return csv_directories
    
    def determine_max_features(self, df):
        """动态确定每个文件的最大特征数"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        total_features = len(numeric_cols)
        
        ratio_based_features = int(total_features * self.max_features_ratio)
        
        if self.max_features_limit is not None:
            final_features = min(ratio_based_features, self.max_features_limit)
        else:
            final_features = ratio_based_features
        
        final_features = max(1, final_features)
        
        return final_features, total_features
    
    def preprocess_data(self, df):
        """预处理数据，动态降维处理"""
        max_features, total_features = self.determine_max_features(df)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data = df[numeric_cols]
        
        # 计算方差并选择前max_features个特征
        variances = data.var()
        top_features = variances.nlargest(max_features).index
        
        # 标准化
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data[top_features])
        
        return data_scaled, top_features, scaler, max_features, total_features
    
    def load_and_combine_folder_data(self, dir_info):
        """加载并合并文件夹内所有CSV文件的数据"""
        all_data = []
        all_file_info = []
        
        print(f"  Loading {len(dir_info['csv_files'])} CSV files...")
        
        for csv_file in dir_info['csv_files']:
            csv_path = os.path.join(dir_info['path'], csv_file)
            
            try:
                df = pd.read_csv(csv_path)
                data_scaled, selected_features, scaler, used_features, total_features = self.preprocess_data(df)
                
                all_data.append(data_scaled)
                all_file_info.append({
                    'file_name': csv_file,
                    'data_shape': df.shape,
                    'processed_shape': data_scaled.shape,
                    'selected_features': selected_features,
                    'used_features': used_features,
                    'total_features': total_features
                })
                
                # print(f"    ✓ {csv_file}: {df.shape} -> {data_scaled.shape}")
                
            except Exception as e:
                print(f"    ✗ {csv_file}: Error loading - {e}")
                continue
        
        if not all_data:
            raise ValueError("No valid data files found in directory")
        
        return all_data, all_file_info
    
    def create_batch_graphs(self, all_data):
        """将多个文件的数据创建为批量图数据"""
        batch_graphs = []
        
        for data_scaled in all_data:
            x = torch.tensor(data_scaled, dtype=torch.float32)
            num_nodes = x.size(0)
            
            # 创建K-NN图
            k = min(10, num_nodes-1)
            try:
                adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
                adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
                edge_index = dense_to_sparse(adj)[0]
            except:
                # 如果K-NN失败，创建线性连接
                edge_index = torch.tensor([[i, i+1] for i in range(num_nodes-1)], dtype=torch.long).t()
                if edge_index.numel() == 0:
                    edge_index = torch.tensor([[0], [0]], dtype=torch.long)
            
            graph = Data(x=x, edge_index=edge_index)
            batch_graphs.append(graph)
        
        return batch_graphs
    
    def train_folder_model(self, dir_info):
        """为单个文件夹训练一个模型"""
        print(f"\nTraining model for folder: {dir_info['relative_path']}")
        print("="*60)
        
        start_time = time.time()
        
        try:
            # 1. 加载并合并文件夹数据
            all_data, all_file_info = self.load_and_combine_folder_data(dir_info)
            
            # 2. 创建批量图数据
            batch_graphs = self.create_batch_graphs(all_data)
            
            # 3. 创建数据加载器
            actual_batch_size = min(self.batch_size, len(batch_graphs))
            dataloader = DataLoader(batch_graphs, batch_size=actual_batch_size, shuffle=True)
            
            # 4. 确定模型输入维度（使用第一个文件的特征维度）
            input_dim = batch_graphs[0].x.size(1)
            
            # 5. 初始化模型
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            gae = SimpleGraphAutoEncoder(
                input_dim, 
                hidden_channels=128,
                embedding_dim=64
            ).to(device)
            
            optimizer = optim.Adam(gae.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50)
            
            # 6. 训练模型
            losses = []
            best_loss = float('inf')
            patience_counter = 0
            
            print(f"  Training with {len(batch_graphs)} files, batch_size={actual_batch_size}")
            print(f"  Model input dimension: {input_dim}")
            
            for epoch in range(self.num_epochs):
                epoch_loss = 0
                num_batches = 0
                
                gae.train()
                for batch_data in dataloader:
                    batch_data = batch_data.to(device)
                    
                    optimizer.zero_grad()
                    graph_embedding, reconstructed = gae(batch_data.x, batch_data.edge_index, batch_data.batch)
                    loss = criterion(reconstructed, batch_data.x)
                    
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                
                avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
                losses.append(avg_loss)
                
                # 学习率调度
                scheduler.step(avg_loss)
                
                # 早停检查
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
                if patience_counter >= self.early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch}")
                    break
                    
                if epoch % 500 == 0:
                    print(f"  Epoch {epoch:4d} | Loss: {avg_loss:.6f}")
            
            # 7. 模型评估
            gae.eval()
            all_r2_scores = []
            all_mse_scores = []
            all_mae_scores = []
            file_results = {}
            
            with torch.no_grad():
                for i, (graph, file_info) in enumerate(zip(batch_graphs, all_file_info)):
                    graph = graph.to(device)
                    batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
                    
                    graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
                    
                    original = graph.x.cpu().numpy()
                    reconstructed_np = reconstructed.cpu().numpy()
                    
                    # 计算指标
                    mse = np.mean((original - reconstructed_np) ** 2)
                    mae = np.mean(np.abs(original - reconstructed_np))
                    
                    original_flat = original.flatten()
                    reconstructed_flat = reconstructed_np.flatten()
                    overall_corr = np.corrcoef(original_flat, reconstructed_flat)[0, 1]
                    overall_r2 = overall_corr ** 2 if not np.isnan(overall_corr) else 0
                    
                    all_r2_scores.append(overall_r2)
                    all_mse_scores.append(mse)
                    all_mae_scores.append(mae)
                    
                    # 存储每个文件的结果
                    file_results[file_info['file_name']] = {
                        'overall_r2': overall_r2,
                        'overall_corr': overall_corr,
                        'mse': mse,
                        'mae': mae,
                        'data_shape': file_info['data_shape'],
                        'processed_shape': file_info['processed_shape'],
                        'used_features': file_info['used_features'],
                        'total_features': file_info['total_features'],
                        'feature_usage_ratio': file_info['used_features'] / file_info['total_features']
                    }
                    
                    print(f"    File {file_info['file_name']}: R²={overall_r2:.4f}, MSE={mse:.6f}")
            
            # 8. 保存模型
            model_save_path = os.path.join(dir_info['path'], 'trained_model.pth')
            torch.save({
                'model_state_dict': gae.state_dict(),
                'model_config': {
                    'input_dim': input_dim,
                    'hidden_channels': 128,
                    'embedding_dim': 64
                },
                'training_info': {
                    'epochs_trained': len(losses),
                    'final_loss': best_loss,
                    'early_stopped': len(losses) < self.num_epochs
                }
            }, model_save_path)
            
            training_time = time.time() - start_time
            
            # 9. 返回结果
            folder_result = {
                'model_path': model_save_path,
                'file_results': file_results,
                'folder_summary': {
                    'avg_r2': np.mean(all_r2_scores),
                    'avg_mse': np.mean(all_mse_scores),
                    'avg_mae': np.mean(all_mae_scores),
                    'num_files': len(all_file_info),
                    'training_time': training_time,
                    'epochs_trained': len(losses),
                    'early_stopped': len(losses) < self.num_epochs,
                    'input_dim': input_dim
                },
                'losses': losses,
                'file_info': all_file_info
            }
            
            # 存储模型引用
            self.models[dir_info['relative_path']] = gae
            
            print(f"  ✓ Folder training completed!")
            print(f"  Average R²: {np.mean(all_r2_scores):.4f}")
            print(f"  Training time: {training_time:.1f}s")
            print(f"  Model saved to: {model_save_path}")
            
            return folder_result
            
        except Exception as e:
            print(f"  ✗ Error training folder {dir_info['relative_path']}: {e}")
            traceback.print_exc()
            return {'error': str(e)}
    
    def create_folder_plots(self, dir_path, folder_result):
        """为文件夹创建可视化图表"""
        if 'error' in folder_result:
            return None
            
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        file_results = folder_result['file_results']
        file_names = list(file_results.keys())
        
        # 1. 各文件的R²分数
        r2_scores = [file_results[name]['overall_r2'] for name in file_names]
        axes[0, 0].bar(range(len(r2_scores)), r2_scores)
        axes[0, 0].set_title('R² Scores by File')
        axes[0, 0].set_xlabel('File Index')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. MSE分布
        mse_scores = [file_results[name]['mse'] for name in file_names]
        axes[0, 1].hist(mse_scores, bins=min(10, len(mse_scores)), alpha=0.7)
        axes[0, 1].set_title('MSE Distribution')
        axes[0, 1].set_xlabel('MSE')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. 特征使用情况
        used_features = [file_results[name]['used_features'] for name in file_names]
        total_features = [file_results[name]['total_features'] for name in file_names]
        
        x = np.arange(len(file_names))
        axes[0, 2].bar(x, total_features, alpha=0.7, label='Total Features')
        axes[0, 2].bar(x, used_features, alpha=0.9, label='Used Features')
        axes[0, 2].set_title('Feature Usage by File')
        axes[0, 2].set_xlabel('File Index')
        axes[0, 2].set_ylabel('Number of Features')
        axes[0, 2].legend()
        
        # 4. 训练损失曲线
        if 'losses' in folder_result:
            axes[1, 0].plot(folder_result['losses'], alpha=0.7)
            axes[1, 0].set_title('Training Loss Curve')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 文件大小分布
        file_sizes = [file_results[name]['data_shape'][0] * file_results[name]['data_shape'][1] 
                     for name in file_names]
        axes[1, 1].hist(file_sizes, bins=min(10, len(file_sizes)), alpha=0.7)
        axes[1, 1].set_title('File Size Distribution')
        axes[1, 1].set_xlabel('Total Data Points')
        axes[1, 1].set_ylabel('Frequency')
        
        # 6. 汇总统计
        summary = folder_result['folder_summary']
        stats_text = f"""Folder Summary:
Files Processed: {summary['num_files']}
Average R²: {summary['avg_r2']:.4f}
Average MSE: {summary['avg_mse']:.6f}
Average MAE: {summary['avg_mae']:.6f}
Training Time: {summary['training_time']:.1f}s
Epochs Trained: {summary['epochs_trained']}
Early Stopped: {summary['early_stopped']}
Input Dimension: {summary['input_dim']}"""
        
        axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes, 
                       fontsize=10, verticalalignment='center')
        axes[1, 2].set_title('Training Summary')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(dir_path, 'folder_training_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def save_results(self):
        """保存所有结果"""
        # 保存JSON结果
        json_path = os.path.join(self.root_path, 'folder_based_training_results.json')
        with open(json_path, 'w') as f:
            # 清理results中的模型对象和大数组
            clean_results = {}
            for folder_path, result in self.results.items():
                if 'error' not in result:
                    clean_result = {
                        'model_path': result['model_path'],
                        'folder_summary': result['folder_summary'],
                        'file_results': {k: {k2: v2 for k2, v2 in v.items() 
                                           if k2 not in ['losses']} 
                                       for k, v in result['file_results'].items()}
                    }
                    clean_results[folder_path] = clean_result
                else:
                    clean_results[folder_path] = result
            
            json.dump({
                'global_summary': self.global_summary,
                'folder_results': clean_results
            }, f, indent=2)
        
        # 保存CSV汇总
        csv_data = []
        for folder_path, result in self.results.items():
            if 'error' not in result:
                for file_name, file_result in result['file_results'].items():
                    csv_data.append({
                        'folder': folder_path,
                        'file_name': file_name,
                        'r2_score': file_result['overall_r2'],
                        'mse': file_result['mse'],
                        'mae': file_result['mae'],
                        'correlation': file_result['overall_corr'],
                        'used_features': file_result['used_features'],
                        'total_features': file_result['total_features'],
                        'feature_usage_ratio': file_result['feature_usage_ratio'],
                        'data_rows': file_result['data_shape'][0],
                        'data_cols': file_result['data_shape'][1],
                        'status': 'success'
                    })
            else:
                csv_data.append({
                    'folder': folder_path,
                    'file_name': 'N/A',
                    'r2_score': np.nan,
                    'mse': np.nan,
                    'mae': np.nan,
                    'correlation': np.nan,
                    'used_features': np.nan,
                    'total_features': np.nan,
                    'feature_usage_ratio': np.nan,
                    'data_rows': np.nan,
                    'data_cols': np.nan,
                    'status': 'failed',
                    'error': result['error']
                })
        
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(self.root_path, 'folder_based_training_summary.csv')
        df.to_csv(csv_path, index=False)
        
        return json_path, csv_path
    
    def run_folder_based_training(self):
        """运行基于文件夹的训练流程"""
        print("="*80)
        print("FOLDER-BASED TRAINING FOR CALCIUM DATA")
        print("="*80)
        print(f"Root path: {self.root_path}")
        print(f"Training parameters:")
        print(f"  Max features ratio: {self.max_features_ratio}")
        print(f"  Max features limit: {self.max_features_limit}")
        print(f"  Num epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Early stopping patience: {self.early_stopping_patience}")
        print()
        
        overall_start_time = time.time()
        
        # 1. 查找所有包含CSV的目录
        csv_directories = self.find_directories_with_csv()
        
        if not csv_directories:
            print("No directories with CSV files found!")
            return None
        
        print(f"\nWill train {len(csv_directories)} models (one per folder)...")
        
        # 2. 为每个文件夹训练模型
        successful_folders = 0
        failed_folders = 0
        
        for i, dir_info in enumerate(csv_directories):
            print(f"\n[{i+1}/{len(csv_directories)}] " + "="*50)
            
            try:
                folder_result = self.train_folder_model(dir_info)
                self.results[dir_info['relative_path']] = folder_result
                
                if 'error' not in folder_result:
                    successful_folders += 1
                    
                    # 创建可视化
                    if self.save_plots:
                        plot_path = self.create_folder_plots(dir_info['path'], folder_result)
                        if plot_path:
                            print(f"  Plots saved to: {plot_path}")
                else:
                    failed_folders += 1
                    
            except Exception as e:
                print(f"  ✗ Failed to process folder {dir_info['relative_path']}: {e}")
                self.results[dir_info['relative_path']] = {'error': str(e)}
                failed_folders += 1
                traceback.print_exc()
                continue
        
        # 3. 计算全局统计
        all_r2_scores = []
        all_training_times = []
        total_files = 0
        
        for result in self.results.values():
            if 'error' not in result:
                summary = result['folder_summary']
                all_r2_scores.append(summary['avg_r2'])
                all_training_times.append(summary['training_time'])
                total_files += summary['num_files']
        
        self.global_summary = {
            'total_folders': len(csv_directories),
            'successful_folders': successful_folders,
            'failed_folders': failed_folders,
            'total_files_processed': total_files,
            'global_avg_r2': np.mean(all_r2_scores) if all_r2_scores else 0,
            'total_training_time': sum(all_training_times),
            'avg_training_time_per_folder': np.mean(all_training_times) if all_training_times else 0,
            'processing_timestamp': datetime.now().isoformat()
        }
        
        # 4. 保存结果
        json_path, csv_path = self.save_results()
        
        # 5. 打印最终汇总
        total_time = time.time() - overall_start_time
        print("\n" + "="*80)
        print("FOLDER-BASED TRAINING COMPLETED")
        print("="*80)
        gs = self.global_summary
        print(f"Total Folders: {gs['total_folders']}")
        print(f"Successful Folders: {gs['successful_folders']}")
        print(f"Failed Folders: {gs['failed_folders']}")
        print(f"Success Rate: {gs['successful_folders']/gs['total_folders']:.1%}")
        print(f"Total Files Processed: {gs['total_files_processed']}")
        print(f"Global Average R²: {gs['global_avg_r2']:.4f}")
        print(f"Total Training Time: {gs['total_training_time']:.1f}s ({gs['total_training_time']/60:.1f} min)")
        print(f"Average Time per Folder: {gs['avg_training_time_per_folder']:.1f}s")
        print(f"Total Processing Time: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"\nResults saved to:")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")
        print(f"\nTrained models saved in respective folder directories.")
        
        return self.results

# 使用示例
def main():
    """主函数"""
    root_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    
    trainer = FolderBasedTrainer(
        root_path=root_path,
        max_features_ratio=1.0,      # 使用100%特征
        max_features_limit=5000,     # 但不超过5000个
        num_epochs=5000,             # 每个文件夹训练5000轮
        batch_size=8,                # 批量大小
        early_stopping_patience=200, # 早停耐心
        save_plots=True
    )
    
    results = trainer.run_folder_based_training()
    return trainer, results

if __name__ == "__main__":
    trainer, results = main()