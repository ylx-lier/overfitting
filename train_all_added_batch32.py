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
from torch.utils.data import Dataset
import time

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder

class GraphDataset(Dataset):
    """自定义图数据集，用于批处理"""
    def __init__(self, data_scaled, sequence_length=100):
        self.data = data_scaled
        self.sequence_length = sequence_length
        
        # 将长时间序列切分成多个子序列
        total_length = len(data_scaled)
        self.sequences = []
        
        if total_length <= sequence_length:
            # 如果数据太短，直接使用
            self.sequences.append(data_scaled)
        else:
            # 切分成多个重叠的序列
            step = sequence_length // 2  # 50%重叠
            for i in range(0, total_length - sequence_length + 1, step):
                seq = data_scaled[i:i + sequence_length]
                self.sequences.append(seq)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        x = torch.tensor(sequence, dtype=torch.float32)
        
        # 为每个序列创建K-NN图
        num_nodes = x.size(0)
        k = min(5, num_nodes - 1)  # 减少邻居数以加速
        
        try:
            adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
            adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
            edge_index = dense_to_sparse(adj)[0]
        except:
            # 如果K-NN失败，创建线性连接
            edge_index = torch.tensor([[i, i+1] for i in range(num_nodes-1)], dtype=torch.long).t()
        
        return Data(x=x, edge_index=edge_index)

class BatchProcessor:
    """优化的批量处理器，支持batch训练"""
    
    def __init__(self, root_path, max_features_ratio=1.0, max_features_limit=None, 
                 num_epochs=500, batch_size=4, sequence_length=100, save_plots=True,
                 early_stopping_patience=50):
        self.root_path = root_path
        self.max_features_ratio = max_features_ratio
        self.max_features_limit = max_features_limit
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.save_plots = save_plots
        self.early_stopping_patience = early_stopping_patience
        self.results = {}
        self.global_summary = {}
        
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
    
    def test_reconstruction_single_file_batched(self, csv_path):
        """使用batch训练的单文件重建测试"""
        start_time = time.time()
        
        # 读取数据
        df = pd.read_csv(csv_path)
        
        # 预处理
        data_scaled, selected_features, scaler, used_features, total_features = self.preprocess_data(df)
        
        # 创建数据集和数据加载器
        dataset = GraphDataset(data_scaled, sequence_length=self.sequence_length)
        
        # 动态调整batch_size
        actual_batch_size = min(self.batch_size, len(dataset))
        dataloader = DataLoader(dataset, batch_size=actual_batch_size, shuffle=True)
        
        # 初始化模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_dim = data_scaled.shape[1]
        
        gae = SimpleGraphAutoEncoder(
            input_dim, 
            hidden_channels=64,  # 减少模型复杂度以加速
            embedding_dim=32
        ).to(device)
        
        optimizer = optim.Adam(gae.parameters(), lr=0.01)  # 增加学习率
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=20, factor=0.5)
        
        # 训练
        losses = []
        best_loss = float('inf')
        patience_counter = 0
        
        print(f"    Training with {len(dataset)} sequences, batch_size={actual_batch_size}")
        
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
                print(f"    Early stopping at epoch {epoch}")
                break
                
            # 每100个epoch打印一次
            if epoch % 100 == 0:
                print(f"    Epoch {epoch:3d} | Loss: {avg_loss:.6f}")
        
        # 最终评估 - 使用整个数据集
        gae.eval()
        with torch.no_grad():
            # 重新创建完整图进行评估
            x = torch.tensor(data_scaled, dtype=torch.float32)
            num_nodes = x.size(0)
            k = min(10, num_nodes-1)
            
            try:
                adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
                adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
                edge_index = dense_to_sparse(adj)[0]
            except:
                edge_index = torch.tensor([[i, i+1] for i in range(num_nodes-1)], dtype=torch.long).t()
            
            full_graph = Data(x=x, edge_index=edge_index).to(device)
            batch = torch.zeros(full_graph.x.size(0), dtype=torch.long).to(device)
            
            graph_embedding, reconstructed = gae(full_graph.x, full_graph.edge_index, batch)
            final_loss = criterion(reconstructed, full_graph.x)
            
            original = full_graph.x.cpu().numpy()
            reconstructed_np = reconstructed.cpu().numpy()
            
            # 计算指标
            mse = np.mean((original - reconstructed_np) ** 2)
            mae = np.mean(np.abs(original - reconstructed_np))
            
            original_flat = original.flatten()
            reconstructed_flat = reconstructed_np.flatten()
            overall_corr = np.corrcoef(original_flat, reconstructed_flat)[0, 1]
            overall_r2 = overall_corr ** 2 if not np.isnan(overall_corr) else 0
            
            training_time = time.time() - start_time
            
            return {
                'overall_r2': overall_r2,
                'overall_corr': overall_corr,
                'mse': mse,
                'mae': mae,
                'final_loss': final_loss.item(),
                'selected_features': selected_features.tolist(),
                'losses': losses,
                'data_shape': df.shape,
                'processed_shape': data_scaled.shape,
                'total_features': total_features,
                'used_features': used_features,
                'feature_usage_ratio': used_features / total_features,
                'training_time': training_time,
                'num_sequences': len(dataset),
                'epochs_trained': len(losses),
                'early_stopped': len(losses) < self.num_epochs
            }
    
    def process_single_directory(self, dir_info):
        """处理单个目录中的所有CSV文件"""
        print(f"\nProcessing directory: {dir_info['relative_path']}")
        print("="*60)
        
        dir_results = {}
        successful_files = 0
        failed_files = 0
        total_training_time = 0
        
        for csv_file in dir_info['csv_files']:
            csv_path = os.path.join(dir_info['path'], csv_file)
            print(f"  Processing: {csv_file}")
            
            try:
                result = self.test_reconstruction_single_file_batched(csv_path)
                dir_results[csv_file] = result
                successful_files += 1
                total_training_time += result['training_time']
                
                print(f"    ✓ R²: {result['overall_r2']:.4f}, MSE: {result['mse']:.6f}")
                print(f"    Features: {result['used_features']}/{result['total_features']} ({result['feature_usage_ratio']:.1%})")
                print(f"    Time: {result['training_time']:.1f}s, Epochs: {result['epochs_trained']}")
                
            except Exception as e:
                dir_results[csv_file] = {"error": str(e)}
                failed_files += 1
                print(f"    ✗ Error: {str(e)[:50]}...")
        
        # 计算目录级别的汇总统计
        successful_results = [r for r in dir_results.values() if "error" not in r]
        if successful_results:
            dir_summary = {
                'avg_r2': np.mean([r['overall_r2'] for r in successful_results]),
                'avg_mse': np.mean([r['mse'] for r in successful_results]),
                'avg_mae': np.mean([r['mae'] for r in successful_results]),
                'avg_feature_usage_ratio': np.mean([r['feature_usage_ratio'] for r in successful_results]),
                'avg_used_features': np.mean([r['used_features'] for r in successful_results]),
                'avg_total_features': np.mean([r['total_features'] for r in successful_results]),
                'avg_training_time': np.mean([r['training_time'] for r in successful_results]),
                'total_training_time': total_training_time,
                'avg_epochs_trained': np.mean([r['epochs_trained'] for r in successful_results]),
                'early_stop_rate': np.mean([r['early_stopped'] for r in successful_results]),
                'successful_files': successful_files,
                'failed_files': failed_files,
                'total_files': len(dir_info['csv_files'])
            }
        else:
            dir_summary = {
                'avg_r2': 0, 'avg_mse': 0, 'avg_mae': 0,
                'avg_feature_usage_ratio': 0, 'avg_used_features': 0, 'avg_total_features': 0,
                'avg_training_time': 0, 'total_training_time': 0, 'avg_epochs_trained': 0,
                'early_stop_rate': 0, 'successful_files': 0, 'failed_files': failed_files,
                'total_files': len(dir_info['csv_files'])
            }
        
        print(f"  Directory Summary: {successful_files}/{len(dir_info['csv_files'])} files successful")
        print(f"  Average R²: {dir_summary['avg_r2']:.4f}")
        print(f"  Total training time: {total_training_time:.1f}s")
        print(f"  Early stop rate: {dir_summary['early_stop_rate']:.1%}")
        
        return {
            'files': dir_results,
            'summary': dir_summary,
            'directory_info': dir_info
        }
    
    def create_directory_plots(self, dir_path, dir_results):
        """为单个目录创建可视化图表（包含训练效率分析）"""
        successful_files = [(name, result) for name, result in dir_results['files'].items() 
                           if "error" not in result]
        
        if not successful_files:
            return None
        
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        
        # 1. R²分数
        file_names = [name[:15] + '...' if len(name) > 15 else name for name, _ in successful_files]
        r2_scores = [result['overall_r2'] for _, result in successful_files]
        
        axes[0, 0].bar(range(len(r2_scores)), r2_scores)
        axes[0, 0].set_title(f'R² Scores - {dir_results["directory_info"]["relative_path"]}')
        axes[0, 0].set_xlabel('File Index')
        axes[0, 0].set_ylabel('R² Score')
        
        # 2. 训练时间分布
        training_times = [result['training_time'] for _, result in successful_files]
        axes[0, 1].hist(training_times, bins=min(10, len(training_times)), alpha=0.7)
        axes[0, 1].set_title('Training Time Distribution')
        axes[0, 1].set_xlabel('Training Time (s)')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. 训练epochs分布
        epochs_trained = [result['epochs_trained'] for _, result in successful_files]
        axes[0, 2].hist(epochs_trained, bins=min(10, len(epochs_trained)), alpha=0.7)
        axes[0, 2].set_title('Epochs Trained Distribution')
        axes[0, 2].set_xlabel('Epochs')
        axes[0, 2].set_ylabel('Frequency')
        
        # 4. MSE分布
        mse_scores = [result['mse'] for _, result in successful_files]
        axes[1, 0].hist(mse_scores, bins=min(10, len(mse_scores)), alpha=0.7)
        axes[1, 0].set_title('MSE Distribution')
        axes[1, 0].set_xlabel('MSE')
        axes[1, 0].set_ylabel('Frequency')
        
        # 5. 特征使用情况
        used_features = [result['used_features'] for _, result in successful_files]
        total_features = [result['total_features'] for _, result in successful_files]
        
        x = np.arange(len(file_names))
        axes[1, 1].bar(x, total_features, alpha=0.7, label='Total Features')
        axes[1, 1].bar(x, used_features, alpha=0.9, label='Used Features')
        axes[1, 1].set_title('Feature Usage by File')
        axes[1, 1].set_xlabel('File Index')
        axes[1, 1].set_ylabel('Number of Features')
        axes[1, 1].legend()
        
        # 6. 训练时间 vs 性能
        axes[1, 2].scatter(training_times, r2_scores, alpha=0.7)
        axes[1, 2].set_title('Training Time vs Performance')
        axes[1, 2].set_xlabel('Training Time (s)')
        axes[1, 2].set_ylabel('R² Score')
        
        # 7. 损失曲线（前3个文件）
        for i, (name, result) in enumerate(successful_files[:3]):
            if 'losses' in result:
                axes[2, 0].plot(result['losses'], label=f'{name[:10]}...', alpha=0.7)
        axes[2, 0].set_title('Training Loss Curves')
        axes[2, 0].set_xlabel('Epoch')
        axes[2, 0].set_ylabel('Loss')
        axes[2, 0].legend()
        
        # 8. Early stopping统计
        early_stopped = [result['early_stopped'] for _, result in successful_files]
        early_stop_counts = [sum(early_stopped), len(early_stopped) - sum(early_stopped)]
        axes[2, 1].pie(early_stop_counts, labels=['Early Stopped', 'Full Training'], autopct='%1.1f%%')
        axes[2, 1].set_title('Early Stopping Statistics')
        
        # 9. 汇总指标
        summary = dir_results['summary']
        metrics = ['Avg R²', 'Success Rate', 'Early Stop Rate']
        values = [summary['avg_r2'], 
                 summary['successful_files'] / summary['total_files'],
                 summary['early_stop_rate']]
        
        axes[2, 2].bar(metrics, values)
        axes[2, 2].set_title('Directory Performance Summary')
        axes[2, 2].set_ylabel('Score')
        
        for i, v in enumerate(values):
            axes[2, 2].text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(dir_path, 'reconstruction_analysis_optimized.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def run_batch_processing(self):
        """运行完整的批量处理流程"""
        print("="*80)
        print("OPTIMIZED BATCH PROCESSING OF ALL CALCIUM DATA DIRECTORIES")
        print("="*80)
        print(f"Root path: {self.root_path}")
        print(f"Parameters:")
        print(f"  Max features ratio: {self.max_features_ratio}")
        print(f"  Max features limit: {self.max_features_limit}")
        print(f"  Num epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Sequence length: {self.sequence_length}")
        print(f"  Early stopping patience: {self.early_stopping_patience}")
        print()
        
        overall_start_time = time.time()
        
        # 1. 查找所有包含CSV的目录
        csv_directories = self.find_directories_with_csv()
        
        if not csv_directories:
            print("No directories with CSV files found!")
            return None
        
        # 2. 处理每个目录
        print(f"\nStarting processing of {len(csv_directories)} directories...")
        
        for i, dir_info in enumerate(csv_directories):
            print(f"\n[{i+1}/{len(csv_directories)}] " + "="*50)
            
            try:
                dir_results = self.process_single_directory(dir_info)
                self.results[dir_info['relative_path']] = dir_results
                
                # 为每个目录创建可视化
                if self.save_plots and dir_results['summary']['successful_files'] > 0:
                    plot_path = self.create_directory_plots(dir_info['path'], dir_results)
                    if plot_path:
                        print(f"  Plots saved to: {plot_path}")
                        
            except Exception as e:
                print(f"  ✗ Failed to process directory {dir_info['relative_path']}: {e}")
                traceback.print_exc()
                continue
        
        # 其余部分保持不变...
        total_time = time.time() - overall_start_time
        print(f"\nTotal processing time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
        
        return self.results

# 使用示例
def main():
    """主函数"""
    root_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    
    processor = BatchProcessor(
        root_path=root_path,
        max_features_ratio=0.8,      # 使用80%的特征以加速
        max_features_limit=3000,     # 限制特征数
        num_epochs=1000,             # 减少最大epochs
        batch_size=8,                # 增加batch size
        sequence_length=200,         # 序列长度
        early_stopping_patience=30,  # 早停耐心
        save_plots=True
    )
    
    results = processor.run_batch_processing()
    return processor, results

if __name__ == "__main__":
    processor, results = main()