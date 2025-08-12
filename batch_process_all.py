import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch_geometric.data import Data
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

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder

class BatchProcessor:
    """批量处理calcium_data_all下所有目录的重建任务"""
    
    def __init__(self, root_path, max_features_ratio=1.0, max_features_limit=None, num_epochs=500, save_plots=True):
        self.root_path = root_path
        self.max_features_ratio = max_features_ratio  # 使用特征的比例 (0.0-1.0)
        self.max_features_limit = max_features_limit  # 绝对上限，None表示无限制
        self.num_epochs = num_epochs
        self.save_plots = save_plots
        self.results = {}
        self.global_summary = {}
        
    def find_directories_with_csv(self):
        """递归查找包含CSV文件的目录"""
        csv_directories = []
        
        for root, dirs, files in os.walk(self.root_path):
            # 检查当前目录是否包含CSV文件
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
        
        # 基于比例计算特征数
        ratio_based_features = int(total_features * self.max_features_ratio)
        
        # 应用绝对上限（如果设置了）
        if self.max_features_limit is not None:
            final_features = min(ratio_based_features, self.max_features_limit)
        else:
            final_features = ratio_based_features
        
        # 确保至少有1个特征
        final_features = max(1, final_features)
        
        return final_features, total_features
    
    def preprocess_data(self, df):
        """预处理数据，动态降维处理"""
        # 动态确定特征数
        max_features, total_features = self.determine_max_features(df)
        
        # 选择方差最大的特征
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data = df[numeric_cols]
        
        # 计算方差并选择前max_features个特征
        variances = data.var()
        top_features = variances.nlargest(max_features).index
        
        # 标准化
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data[top_features])
        
        return data_scaled, top_features, scaler, max_features, total_features
    
    def test_reconstruction_single_file(self, csv_path):
        """单文件重建测试"""
        # 读取数据
        df = pd.read_csv(csv_path)
        
        # 预处理（动态确定特征数）
        data_scaled, selected_features, scaler, used_features, total_features = self.preprocess_data(df)
        
        # 创建图数据
        x = torch.tensor(data_scaled, dtype=torch.float32)
        num_nodes = x.size(0)
        
        # 创建更稀疏的邻接矩阵（K-NN图）
        k = min(10, num_nodes-1)  # 连接到10个最近邻
        adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
        adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
        edge_index = dense_to_sparse(adj)[0]
        
        graph = Data(x=x, edge_index=edge_index)
        
        # 初始化模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_dim = x.size(1)
        gae = SimpleGraphAutoEncoder(
            input_dim, 
            hidden_channels=128,
            embedding_dim=64
        ).to(device)
        
        optimizer = optim.Adam(gae.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        # 训练
        graph = graph.to(device)
        batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
        
        losses = []
        
        for epoch in range(self.num_epochs):
            gae.train()
            optimizer.zero_grad()
            
            graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
            loss = criterion(reconstructed, graph.x)
            
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        # 最终评估
        gae.eval()
        with torch.no_grad():
            graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
            final_loss = criterion(reconstructed, graph.x)
            
            original = graph.x.cpu().numpy()
            reconstructed_np = reconstructed.cpu().numpy()
            
            # 计算整体指标
            mse = np.mean((original - reconstructed_np) ** 2)
            mae = np.mean(np.abs(original - reconstructed_np))
            
            # 计算总体相关性
            original_flat = original.flatten()
            reconstructed_flat = reconstructed_np.flatten()
            overall_corr = np.corrcoef(original_flat, reconstructed_flat)[0, 1]
            overall_r2 = overall_corr ** 2 if not np.isnan(overall_corr) else 0
            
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
                'feature_usage_ratio': used_features / total_features
            }
    
    def process_single_directory(self, dir_info):
        """处理单个目录中的所有CSV文件"""
        print(f"\nProcessing directory: {dir_info['relative_path']}")
        print("="*60)
        
        dir_results = {}
        successful_files = 0
        failed_files = 0
        
        for csv_file in dir_info['csv_files']:
            csv_path = os.path.join(dir_info['path'], csv_file)
            print(f"  Processing: {csv_file}")
            
            try:
                result = self.test_reconstruction_single_file(csv_path)
                dir_results[csv_file] = result
                successful_files += 1
                print(f"    ✓ R²: {result['overall_r2']:.4f}, MSE: {result['mse']:.6f}")
                print(f"    Features: {result['used_features']}/{result['total_features']} ({result['feature_usage_ratio']:.1%})")
                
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
                'successful_files': successful_files,
                'failed_files': failed_files,
                'total_files': len(dir_info['csv_files'])
            }
        else:
            dir_summary = {
                'avg_r2': 0,
                'avg_mse': 0,
                'avg_mae': 0,
                'avg_feature_usage_ratio': 0,
                'avg_used_features': 0,
                'avg_total_features': 0,
                'successful_files': 0,
                'failed_files': failed_files,
                'total_files': len(dir_info['csv_files'])
            }
        
        print(f"  Directory Summary: {successful_files}/{len(dir_info['csv_files'])} files successful")
        print(f"  Average R²: {dir_summary['avg_r2']:.4f}")
        print(f"  Average Features: {dir_summary['avg_used_features']:.0f}/{dir_summary['avg_total_features']:.0f} ({dir_summary['avg_feature_usage_ratio']:.1%})")
        
        return {
            'files': dir_results,
            'summary': dir_summary,
            'directory_info': dir_info
        }
    
    def create_directory_plots(self, dir_path, dir_results):
        """为单个目录创建可视化图表"""
        successful_files = [(name, result) for name, result in dir_results['files'].items() 
                           if "error" not in result]
        
        if not successful_files:
            return None
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. R²分数
        file_names = [name[:15] + '...' if len(name) > 15 else name for name, _ in successful_files]
        r2_scores = [result['overall_r2'] for _, result in successful_files]
        
        axes[0, 0].bar(range(len(r2_scores)), r2_scores)
        axes[0, 0].set_title(f'R² Scores - {dir_results["directory_info"]["relative_path"]}')
        axes[0, 0].set_xlabel('File Index')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. MSE分布
        mse_scores = [result['mse'] for _, result in successful_files]
        axes[0, 1].hist(mse_scores, bins=min(10, len(mse_scores)), alpha=0.7)
        axes[0, 1].set_title('MSE Distribution')
        axes[0, 1].set_xlabel('MSE')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. 特征使用情况
        used_features = [result['used_features'] for _, result in successful_files]
        total_features = [result['total_features'] for _, result in successful_files]
        
        x = np.arange(len(file_names))
        axes[0, 2].bar(x, total_features, alpha=0.7, label='Total Features')
        axes[0, 2].bar(x, used_features, alpha=0.9, label='Used Features')
        axes[0, 2].set_title('Feature Usage by File')
        axes[0, 2].set_xlabel('File Index')
        axes[0, 2].set_ylabel('Number of Features')
        axes[0, 2].legend()
        
        # 4. 损失曲线
        for i, (name, result) in enumerate(successful_files[:3]):  # 显示前3个
            if 'losses' in result:
                axes[1, 0].plot(result['losses'], label=f'{name[:10]}...', alpha=0.7)
        axes[1, 0].set_title('Training Loss Curves')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        
        # 5. 特征使用比例分布
        feature_ratios = [result['feature_usage_ratio'] for _, result in successful_files]
        axes[1, 1].hist(feature_ratios, bins=min(10, len(feature_ratios)), alpha=0.7)
        axes[1, 1].set_title('Feature Usage Ratio Distribution')
        axes[1, 1].set_xlabel('Usage Ratio')
        axes[1, 1].set_ylabel('Frequency')
        
        # 6. 汇总指标
        summary = dir_results['summary']
        metrics = ['Avg R²', 'Success Rate', 'Avg Feature Ratio']
        values = [summary['avg_r2'], 
                 summary['successful_files'] / summary['total_files'],
                 summary['avg_feature_usage_ratio']]
        
        axes[1, 2].bar(metrics, values)
        axes[1, 2].set_title('Directory Performance Summary')
        axes[1, 2].set_ylabel('Score')
        
        for i, v in enumerate(values):
            axes[1, 2].text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(dir_path, 'reconstruction_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def create_global_summary_plots(self):
        """创建全局汇总图表"""
        # 收集所有成功的目录结果
        successful_dirs = [(path, result) for path, result in self.results.items() 
                          if result['summary']['successful_files'] > 0]
        
        if not successful_dirs:
            print("No successful directories to plot.")
            return None
        
        fig, axes = plt.subplots(3, 3, figsize=(20, 18))
        
        # 1. 各目录平均R²
        dir_names = [path.split('/')[-1] for path, _ in successful_dirs]
        avg_r2s = [result['summary']['avg_r2'] for _, result in successful_dirs]
        
        axes[0, 0].bar(range(len(avg_r2s)), avg_r2s)
        axes[0, 0].set_title('Average R² by Directory')
        axes[0, 0].set_xlabel('Directory')
        axes[0, 0].set_ylabel('Average R²')
        axes[0, 0].set_xticks(range(len(dir_names)))
        axes[0, 0].set_xticklabels(dir_names, rotation=45, ha='right')
        
        # 2. 成功率分布
        success_rates = [result['summary']['successful_files'] / result['summary']['total_files'] 
                        for _, result in successful_dirs]
        axes[0, 1].hist(success_rates, bins=10, alpha=0.7)
        axes[0, 1].set_title('Success Rate Distribution')
        axes[0, 1].set_xlabel('Success Rate')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. 特征数量分布
        avg_total_features = [result['summary']['avg_total_features'] for _, result in successful_dirs]
        avg_used_features = [result['summary']['avg_used_features'] for _, result in successful_dirs]
        
        x = np.arange(len(dir_names))
        width = 0.35
        axes[0, 2].bar(x - width/2, avg_total_features, width, label='Avg Total Features', alpha=0.7)
        axes[0, 2].bar(x + width/2, avg_used_features, width, label='Avg Used Features', alpha=0.9)
        axes[0, 2].set_title('Feature Usage by Directory')
        axes[0, 2].set_xlabel('Directory')
        axes[0, 2].set_ylabel('Number of Features')
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(dir_names, rotation=45, ha='right')
        axes[0, 2].legend()
        
        # 4. MSE分布对比
        all_mse = []
        for _, result in successful_dirs:
            for file_result in result['files'].values():
                if 'mse' in file_result:
                    all_mse.append(file_result['mse'])
        
        axes[1, 0].hist(all_mse, bins=20, alpha=0.7)
        axes[1, 0].set_title('Global MSE Distribution')
        axes[1, 0].set_xlabel('MSE')
        axes[1, 0].set_ylabel('Frequency')
        
        # 5. R²分布对比
        all_r2 = []
        for _, result in successful_dirs:
            for file_result in result['files'].values():
                if 'overall_r2' in file_result:
                    all_r2.append(file_result['overall_r2'])
        
        axes[1, 1].hist(all_r2, bins=20, alpha=0.7)
        axes[1, 1].set_title('Global R² Distribution')
        axes[1, 1].set_xlabel('R²')
        axes[1, 1].set_ylabel('Frequency')
        
        # 6. 特征使用比例分布
        all_feature_ratios = []
        for _, result in successful_dirs:
            for file_result in result['files'].values():
                if 'feature_usage_ratio' in file_result:
                    all_feature_ratios.append(file_result['feature_usage_ratio'])
        
        axes[1, 2].hist(all_feature_ratios, bins=20, alpha=0.7)
        axes[1, 2].set_title('Global Feature Usage Ratio Distribution')
        axes[1, 2].set_xlabel('Feature Usage Ratio')
        axes[1, 2].set_ylabel('Frequency')
        
        # 7. 特征数量 vs 性能关系
        all_used_features = []
        all_performance = []
        for _, result in successful_dirs:
            for file_result in result['files'].values():
                if 'used_features' in file_result and 'overall_r2' in file_result:
                    all_used_features.append(file_result['used_features'])
                    all_performance.append(file_result['overall_r2'])
        
        axes[2, 0].scatter(all_used_features, all_performance, alpha=0.6)
        axes[2, 0].set_title('Feature Count vs Performance')
        axes[2, 0].set_xlabel('Used Features')
        axes[2, 0].set_ylabel('R² Score')
        
        # 8. 文件大小分布
        all_file_sizes = []
        for _, result in successful_dirs:
            for file_result in result['files'].values():
                if 'data_shape' in file_result:
                    rows, cols = file_result['data_shape']
                    all_file_sizes.append(rows * cols)
        
        axes[2, 1].hist(all_file_sizes, bins=20, alpha=0.7)
        axes[2, 1].set_title('File Size Distribution (Rows × Columns)')
        axes[2, 1].set_xlabel('Total Data Points')
        axes[2, 1].set_ylabel('Frequency')
        
        # 9. 全局统计摘要
        global_stats = self.global_summary
        stats_text = f"""Global Summary:
Total Directories: {global_stats['total_directories']}
Total Files: {global_stats['total_files']}
Successful Files: {global_stats['successful_files']}
Success Rate: {global_stats['global_success_rate']:.2%}

Average Metrics:
R²: {global_stats['avg_r2']:.4f}
MSE: {global_stats['avg_mse']:.6f}
MAE: {global_stats['avg_mae']:.6f}

Feature Usage:
Avg Used Features: {global_stats.get('avg_used_features', 'N/A'):.0f}
Avg Total Features: {global_stats.get('avg_total_features', 'N/A'):.0f}
Avg Usage Ratio: {global_stats.get('avg_feature_usage_ratio', 'N/A'):.1%}"""
        
        axes[2, 2].text(0.1, 0.5, stats_text, transform=axes[2, 2].transAxes, 
                       fontsize=10, verticalalignment='center')
        axes[2, 2].set_title('Global Statistics')
        axes[2, 2].axis('off')
        
        plt.tight_layout()
        
        # 保存全局汇总图
        global_plot_path = os.path.join(self.root_path, 'global_reconstruction_summary.png')
        plt.savefig(global_plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return global_plot_path
    
    def calculate_global_summary(self):
        """计算全局汇总统计"""
        total_directories = len(self.results)
        total_files = 0
        successful_files = 0
        all_r2 = []
        all_mse = []
        all_mae = []
        all_used_features = []
        all_total_features = []
        all_feature_ratios = []
        
        for dir_result in self.results.values():
            total_files += dir_result['summary']['total_files']
            successful_files += dir_result['summary']['successful_files']
            
            for file_result in dir_result['files'].values():
                if 'overall_r2' in file_result:
                    all_r2.append(file_result['overall_r2'])
                    all_mse.append(file_result['mse'])
                    all_mae.append(file_result['mae'])
                    all_used_features.append(file_result['used_features'])
                    all_total_features.append(file_result['total_features'])
                    all_feature_ratios.append(file_result['feature_usage_ratio'])
        
        self.global_summary = {
            'total_directories': total_directories,
            'total_files': total_files,
            'successful_files': successful_files,
            'global_success_rate': successful_files / total_files if total_files > 0 else 0,
            'avg_r2': np.mean(all_r2) if all_r2 else 0,
            'avg_mse': np.mean(all_mse) if all_mse else 0,
            'avg_mae': np.mean(all_mae) if all_mae else 0,
            'avg_used_features': np.mean(all_used_features) if all_used_features else 0,
            'avg_total_features': np.mean(all_total_features) if all_total_features else 0,
            'avg_feature_usage_ratio': np.mean(all_feature_ratios) if all_feature_ratios else 0,
            'processing_timestamp': datetime.now().isoformat(),
            'config': {
                'max_features_ratio': self.max_features_ratio,
                'max_features_limit': self.max_features_limit,
                'num_epochs': self.num_epochs
            }
        }
    
    def save_all_results(self):
        """保存所有结果到文件"""
        # 保存详细的JSON结果
        results_with_summary = {
            'global_summary': self.global_summary,
            'directory_results': self.results
        }
        
        json_path = os.path.join(self.root_path, 'batch_processing_results.json')
        with open(json_path, 'w') as f:
            # 移除losses数组以减小文件大小
            clean_results = {}
            for dir_path, dir_result in self.results.items():
                clean_dir_result = dict(dir_result)
                clean_files = {}
                for file_name, file_result in dir_result['files'].items():
                    if 'error' not in file_result:
                        clean_file_result = {k: v for k, v in file_result.items() if k != 'losses'}
                        clean_files[file_name] = clean_file_result
                    else:
                        clean_files[file_name] = file_result
                clean_dir_result['files'] = clean_files
                clean_results[dir_path] = clean_dir_result
            
            json.dump({'global_summary': self.global_summary, 'directory_results': clean_results}, f, indent=2)
        
        # 保存CSV汇总
        csv_data = []
        for dir_path, dir_result in self.results.items():
            for file_name, file_result in dir_result['files'].items():
                if 'error' not in file_result:
                    csv_data.append({
                        'directory': dir_path,
                        'file_name': file_name,
                        'r2_score': file_result['overall_r2'],
                        'mse': file_result['mse'],
                        'mae': file_result['mae'],
                        'correlation': file_result['overall_corr'],
                        'final_loss': file_result['final_loss'],
                        'original_shape_rows': file_result['data_shape'][0],
                        'original_shape_cols': file_result['data_shape'][1],
                        'total_features': file_result['total_features'],
                        'used_features': file_result['used_features'],
                        'feature_usage_ratio': file_result['feature_usage_ratio'],
                        'processed_features': file_result['processed_shape'][1],
                        'status': 'success'
                    })
                else:
                    csv_data.append({
                        'directory': dir_path,
                        'file_name': file_name,
                        'r2_score': np.nan,
                        'mse': np.nan,
                        'mae': np.nan,
                        'correlation': np.nan,
                        'final_loss': np.nan,
                        'original_shape_rows': np.nan,
                        'original_shape_cols': np.nan,
                        'total_features': np.nan,
                        'used_features': np.nan,
                        'feature_usage_ratio': np.nan,
                        'processed_features': np.nan,
                        'status': 'failed',
                        'error': file_result['error']
                    })
        
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(self.root_path, 'batch_processing_summary.csv')
        df.to_csv(csv_path, index=False)
        
        return json_path, csv_path
    
    def run_batch_processing(self):
        """运行完整的批量处理流程"""
        print("="*80)
        print("BATCH PROCESSING OF ALL CALCIUM DATA DIRECTORIES")
        print("="*80)
        print(f"Root path: {self.root_path}")
        print(f"Parameters:")
        print(f"  Max features ratio: {self.max_features_ratio}")
        print(f"  Max features limit: {self.max_features_limit}")
        print(f"  Num epochs: {self.num_epochs}")
        print()
        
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
        
        # 3. 计算全局汇总
        self.calculate_global_summary()
        
        # 4. 创建全局可视化
        if self.save_plots:
            global_plot_path = self.create_global_summary_plots()
            if global_plot_path:
                print(f"\nGlobal summary plots saved to: {global_plot_path}")
        
        # 5. 保存所有结果
        json_path, csv_path = self.save_all_results()
        
        # 6. 打印最终汇总
        print("\n" + "="*80)
        print("FINAL GLOBAL SUMMARY")
        print("="*80)
        gs = self.global_summary
        print(f"Total Directories Processed: {gs['total_directories']}")
        print(f"Total Files: {gs['total_files']}")
        print(f"Successful Files: {gs['successful_files']}")
        print(f"Global Success Rate: {gs['global_success_rate']:.2%}")
        print(f"Average R²: {gs['avg_r2']:.4f}")
        print(f"Average MSE: {gs['avg_mse']:.6f}")
        print(f"Average MAE: {gs['avg_mae']:.6f}")
        print(f"Average Used Features: {gs['avg_used_features']:.0f}")
        print(f"Average Total Features: {gs['avg_total_features']:.0f}")
        print(f"Average Feature Usage Ratio: {gs['avg_feature_usage_ratio']:.1%}")
        print(f"\nResults saved to:")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")
        
        return self.results

# 使用示例
def main():
    """主函数"""
    # 配置参数
    root_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    
    # 创建处理器并运行
    processor = BatchProcessor(
        root_path=root_path,
        max_features_ratio=1.0,      # 使用100%的特征
        max_features_limit=5000,     # 但不超过5000个特征
        num_epochs=10000,
        save_plots=True
    )
    
    results = processor.run_batch_processing()
    return processor, results

if __name__ == "__main__":
    processor, results = main()