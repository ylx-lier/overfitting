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

# 添加模型路径
sys.path.append('/home/featurize/work/ylx/MEA/gae/classification_for_all_data')
from simple_gae import SimpleGraphAutoEncoder
# 添加新的统一训练函数
'''
def train_unified_model(folder_path, max_features=100, num_epochs=500):
    """训练一个统一的模型，使用所有文件的数据"""
    print("Training Unified Model on All Files")
    print("="*60)
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    
    if not csv_files:
        print("No CSV files found!")
        return None, None, None
    
    # 收集所有数据进行特征选择
    all_data = []
    valid_files = []
    
    print("Loading all files for feature selection...")
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                all_data.append(df[numeric_cols])
                valid_files.append(csv_path)
                print(f"  Loaded: {os.path.basename(csv_path)} - Shape: {df.shape}")
        except Exception as e:
            print(f"  Error loading {os.path.basename(csv_path)}: {e}")
    
    if not all_data:
        print("No valid data files found!")
        return None, None, None
    
    # 合并所有数据进行特征选择
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Combined data shape: {combined_data.shape}")
    
    # 处理NaN值 - 用列均值填充
    print("Handling missing values...")
    combined_data = combined_data.fillna(combined_data.mean())
    
    # 如果仍有NaN（比如整列都是NaN），用0填充
    combined_data = combined_data.fillna(0)
    
    # 检查是否还有NaN
    nan_count = combined_data.isnull().sum().sum()
    if nan_count > 0:
        print(f"Warning: Still have {nan_count} NaN values after preprocessing")
        combined_data = combined_data.fillna(0)  # 强制用0填充剩余的NaN
    
    print(f"Data preprocessing completed. NaN values: {combined_data.isnull().sum().sum()}")
    
    # 选择全局最佳特征
    variances = combined_data.var()
    top_features = variances.nlargest(max_features).index
    print(f"Selected {len(top_features)} features based on global variance")
    
    # 使用合并数据训练标准化器
    scaler = StandardScaler()
    combined_scaled = scaler.fit_transform(combined_data[top_features])
    
    # 创建图数据用于训练
    x = torch.tensor(combined_scaled, dtype=torch.float32)
    num_nodes = x.size(0)
    
    # 再次检查tensor中是否有NaN
    if torch.isnan(x).any():
        print("Warning: NaN detected in tensor, replacing with zeros")
        x = torch.nan_to_num(x, nan=0.0)
    
    # 创建K-NN图 (使用较小的k值以避免内存问题)
    k = min(5, num_nodes-1)  # 减少连接数以节省内存
    print(f"Building K-NN graph with k={k}...")
    
    adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
    adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
    edge_index = dense_to_sparse(adj)[0]
    
    graph = Data(x=x, edge_index=edge_index)
    '''
def train_unified_model(folder_path, max_features=100, num_epochs=500):
    """训练一个统一的模型，使用所有文件的数据"""
    print("Training Unified Model on All Files")
    print("="*60)
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    
    if not csv_files:
        print("No CSV files found!")
        return None, None, None
    
    # 收集所有数据进行特征选择
    all_data = []
    valid_files = []
    
    print("Loading all files for feature selection...")
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                all_data.append(df[numeric_cols])
                valid_files.append(csv_path)
                print(f"  Loaded: {os.path.basename(csv_path)} - Shape: {df.shape}")
        except Exception as e:
            print(f"  Error loading {os.path.basename(csv_path)}: {e}")
    
    if not all_data:
        print("No valid data files found!")
        return None, None, None
    
    # 合并所有数据进行特征选择
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Combined data shape: {combined_data.shape}")
    
    # 选择全局最佳特征
    variances = combined_data.var()
    top_features = variances.nlargest(max_features).index
    print(f"Selected {len(top_features)} features based on global variance")
    
    # 使用合并数据训练标准化器
    scaler = StandardScaler()
    combined_scaled = scaler.fit_transform(combined_data[top_features])
    
    # 创建图数据用于训练
    x = torch.tensor(combined_scaled, dtype=torch.float32)
    num_nodes = x.size(0)
    
    # 创建K-NN图 (使用较小的k值以避免内存问题)
    k = min(5, num_nodes-1)  # 减少连接数以节省内存
    print(f"Building K-NN graph with k={k}...")
    
    adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
    adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
    edge_index = dense_to_sparse(adj)[0]
    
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
    print(f"\nTraining unified model for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        gae.train()
        optimizer.zero_grad()
        
        graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
        loss = criterion(reconstructed, graph.x)
        
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        
        if epoch % 1000 == 0:
            print(f'Epoch {epoch:4d} | Loss: {loss.item():.6f}')
    
    print(f"Training completed. Final loss: {losses[-1]:.6f}")
    
    return gae, scaler, top_features, losses

def test_with_unified_model(gae, scaler, selected_features, csv_path):
    """使用统一训练的模型测试单个文件"""
    file_name = os.path.basename(csv_path)
    
    try:
        # 读取数据
        df = pd.read_csv(csv_path)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data = df[numeric_cols]
        
        # 使用统一的特征和标准化器
        # 只选择在训练时使用的特征
        available_features = [f for f in selected_features if f in data.columns]
        if len(available_features) < len(selected_features):
            print(f"Warning: {file_name} missing {len(selected_features) - len(available_features)} features")
        
        # 对缺失的特征用0填充
        data_aligned = pd.DataFrame(index=data.index, columns=selected_features)
        for feature in selected_features:
            if feature in data.columns:
                data_aligned[feature] = data[feature]
            else:
                data_aligned[feature] = 0  # 缺失特征用0填充
        
        # 标准化
        data_scaled = scaler.transform(data_aligned)
        
        # 创建图数据
        x = torch.tensor(data_scaled, dtype=torch.float32)
        num_nodes = x.size(0)
        
        k = min(10, num_nodes-1)
        adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
        adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
        edge_index = dense_to_sparse(adj)[0]
        
        graph = Data(x=x, edge_index=edge_index)
        
        # 评估
        device = next(gae.parameters()).device
        graph = graph.to(device)
        batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
        
        gae.eval()
        with torch.no_grad():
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
            
            return {
                'overall_r2': overall_r2,
                'overall_corr': overall_corr,
                'mse': mse,
                'mae': mae,
                'num_samples': len(data),
                'num_available_features': len(available_features),
                'original': original,
                'reconstructed': reconstructed_np
            }
            
    except Exception as e:
        return {"error": str(e)}

def test_reconstruction_unified_model(folder_path, max_features=100, num_epochs=500, save_plots=True):
    """使用统一模型对多个文件进行重建测试"""
    print("Unified Model Reconstruction Test")
    print("="*60)
    
    # 第一步：训练统一模型
    gae, scaler, selected_features, training_losses = train_unified_model(
        folder_path, max_features, num_epochs
    )
    
    if gae is None:
        print("Failed to train unified model!")
        return None
    
    # 第二步：使用统一模型测试所有文件
    print("\n" + "="*60)
    print("Testing All Files with Unified Model")
    print("="*60)
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    all_results = {}
    
    for i, csv_path in enumerate(csv_files):
        file_name = os.path.basename(csv_path)
        print(f"\nTesting file {i+1}/{len(csv_files)}: {file_name}")
        
        result = test_with_unified_model(gae, scaler, selected_features, csv_path)
        all_results[file_name] = result
        
        if "error" not in result:
            print(f"  R²: {result['overall_r2']:.4f}, MSE: {result['mse']:.6f}")
        else:
            print(f"  ERROR: {result['error']}")
    
    # 汇总结果
    print("\n" + "="*60)
    print("UNIFIED MODEL SUMMARY")
    print("="*60)
    
    successful_files = []
    failed_files = []
    
    for file_name, result in all_results.items():
        if "error" not in result:
            successful_files.append((file_name, result))
            print(f"{file_name}:")
            print(f"  R²: {result['overall_r2']:.4f}")
            print(f"  MSE: {result['mse']:.6f}")
            print(f"  MAE: {result['mae']:.6f}")
            print(f"  Available Features: {result['num_available_features']}/{len(selected_features)}")
        else:
            failed_files.append((file_name, result['error']))
            print(f"{file_name}: ERROR - {result['error']}")
    
    if successful_files:
        # 计算平均性能
        avg_r2 = np.mean([r['overall_r2'] for _, r in successful_files])
        avg_mse = np.mean([r['mse'] for _, r in successful_files])
        avg_mae = np.mean([r['mae'] for _, r in successful_files])
        
        print(f"\nAverage across {len(successful_files)} files:")
        print(f"  Average R²: {avg_r2:.4f}")
        print(f"  Average MSE: {avg_mse:.6f}")
        print(f"  Average MAE: {avg_mae:.6f}")
        
        # 生成汇总可视化
        if save_plots:
            create_unified_model_plots(successful_files, folder_path, training_losses)
    
    # 添加训练信息到结果中
    unified_results = {
        'model_info': {
            'total_training_samples': len(selected_features),
            'selected_features': list(selected_features),
            'training_losses': training_losses,
            'final_training_loss': training_losses[-1] if training_losses else None
        },
        'file_results': all_results,
        'summary': {
            'successful_files': len(successful_files),
            'failed_files': len(failed_files),
            'avg_r2': avg_r2 if successful_files else 0,
            'avg_mse': avg_mse if successful_files else 0,
            'avg_mae': avg_mae if successful_files else 0
        }
    }
    
    return unified_results

def create_unified_model_plots(successful_files, folder_path, training_losses):
    """为统一模型创建可视化图表"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 统一模型训练损失曲线
    axes[0, 0].plot(training_losses, 'b-', alpha=0.7, linewidth=2)
    axes[0, 0].set_title('Unified Model Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')  # 使用对数刻度
    
    # 2. 各文件的R²分数
    file_names = [name[:20] + '...' if len(name) > 20 else name for name, _ in successful_files]
    r2_scores = [result['overall_r2'] for _, result in successful_files]
    
    bars = axes[0, 1].bar(range(len(r2_scores)), r2_scores, alpha=0.7)
    axes[0, 1].set_title('R² Scores by File (Unified Model)')
    axes[0, 1].set_xlabel('File Index')
    axes[0, 1].set_ylabel('R² Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 为每个柱子添加数值标签
    for i, (bar, score) in enumerate(zip(bars, r2_scores)):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 3. MSE vs R²散点图
    mse_scores = [result['mse'] for _, result in successful_files]
    axes[0, 2].scatter(mse_scores, r2_scores, alpha=0.7, s=60)
    axes[0, 2].set_title('MSE vs R² Relationship')
    axes[0, 2].set_xlabel('MSE')
    axes[0, 2].set_ylabel('R² Score')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 特征可用性分析
    feature_availability = [result['num_available_features'] for _, result in successful_files]
    total_features = max(feature_availability) if feature_availability else 0
    
    axes[1, 0].hist(feature_availability, bins=min(10, len(set(feature_availability))), 
                   alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Feature Availability Distribution')
    axes[1, 0].set_xlabel('Number of Available Features')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 性能指标对比
    metrics = ['R²', 'MSE (×1000)', 'MAE (×1000)']
    mae_scores = [result['mae'] for _, result in successful_files]
    avg_metrics = [np.mean(r2_scores), 
                  np.mean(mse_scores) * 1000,  # 放大显示
                  np.mean(mae_scores) * 1000]   # 放大显示
    
    bars = axes[1, 1].bar(metrics, avg_metrics, 
                         color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.7)
    axes[1, 1].set_title('Average Performance Metrics')
    axes[1, 1].set_ylabel('Value')
    
    # 在柱状图上添加数值
    for bar, value in zip(bars, avg_metrics):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(avg_metrics)*0.01,
                       f'{value:.3f}', ha='center', va='bottom')
    
    # 6. 样本数量 vs 性能关系
    sample_counts = [result['num_samples'] for _, result in successful_files]
    axes[1, 2].scatter(sample_counts, r2_scores, alpha=0.7, s=60, c=mse_scores, 
                      cmap='viridis_r')
    axes[1, 2].set_title('Sample Count vs R² (Color = MSE)')
    axes[1, 2].set_xlabel('Number of Samples')
    axes[1, 2].set_ylabel('R² Score')
    axes[1, 2].grid(True, alpha=0.3)
    
    # 添加颜色条
    cbar = plt.colorbar(axes[1, 2].collections[0], ax=axes[1, 2])
    cbar.set_label('MSE')
    
    plt.tight_layout()
    
    # 保存图表
    save_path = os.path.join(folder_path, 'unified_model_summary.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nUnified model plots saved to: {save_path}")
    plt.show()
    
    return save_path

def save_unified_results_to_csv(unified_results, folder_path):
    """保存统一模型结果到CSV文件"""
    # 准备数据
    data_rows = []
    
    for file_name, result in unified_results['file_results'].items():
        if "error" not in result:
            data_rows.append({
                'file_name': file_name,
                'r2_score': result['overall_r2'],
                'correlation': result['overall_corr'],
                'mse': result['mse'],
                'mae': result['mae'],
                'num_samples': result['num_samples'],
                'num_available_features': result['num_available_features'],
                'total_features': len(unified_results['model_info']['selected_features']),
                'feature_completeness': result['num_available_features'] / len(unified_results['model_info']['selected_features']),
                'status': 'success'
            })
        else:
            data_rows.append({
                'file_name': file_name,
                'r2_score': np.nan,
                'correlation': np.nan,
                'mse': np.nan,
                'mae': np.nan,
                'num_samples': np.nan,
                'num_available_features': np.nan,
                'total_features': len(unified_results['model_info']['selected_features']),
                'feature_completeness': np.nan,
                'status': 'failed',
                'error': result['error']
            })
    
    # 创建DataFrame并保存
    df_results = pd.DataFrame(data_rows)
    csv_path = os.path.join(folder_path, 'unified_model_results_summary.csv')
    df_results.to_csv(csv_path, index=False)
    
    # 保存模型信息
    model_info_path = os.path.join(folder_path, 'unified_model_info.csv')
    model_info_df = pd.DataFrame({
        'selected_features': unified_results['model_info']['selected_features'],
        'feature_index': range(len(unified_results['model_info']['selected_features']))
    })
    model_info_df.to_csv(model_info_path, index=False)
    
    print(f"Results saved to: {csv_path}")
    print(f"Model info saved to: {model_info_path}")
    print(f"\nSummary statistics:")
    print(df_results.describe())
    
    return csv_path, df_results

# 添加使用统一模型的运行示例
def run_unified_model_test():
    """运行统一模型测试的示例函数"""
    folder_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all/GABA_all/day90_GABA"
    save_path = "/home/featurize/work/ylx/MEA/overfitting/"
    
    # 使用统一模型进行测试
    unified_results = test_reconstruction_unified_model(
        folder_path=folder_path,
        max_features=100,  # 可以调整
        num_epochs=1000,   # 可以调整
        save_plots=True
    )
    
    if unified_results:
        # 保存结果
        csv_path, df_results = save_unified_results_to_csv(unified_results, save_path)
        
        # 打印最终总结
        print("\n" + "="*80)
        print("UNIFIED MODEL TEST COMPLETED")
        print("="*80)
        print(f"Total files processed: {len(unified_results['file_results'])}")
        print(f"Successful: {unified_results['summary']['successful_files']}")
        print(f"Failed: {unified_results['summary']['failed_files']}")
        print(f"Average R²: {unified_results['summary']['avg_r2']:.4f}")
        print(f"Average MSE: {unified_results['summary']['avg_mse']:.6f}")
        print(f"Average MAE: {unified_results['summary']['avg_mae']:.6f}")
        
        return unified_results
    else:
        print("Unified model test failed!")
        return None

# 注释掉原来的多文件测试，改用统一模型测试
# save_path = "/home/featurize/work/ylx/MEA/overfitting/"
# results = test_reconstruction_multiple_files(
#     folder_path="/home/featurize/work/ylx/MEA/data/calcium_data_all/GABA_all/day90_GABA",
#     max_features=4570,
#     num_epochs=10000,
#     save_plots=True
# )

# 使用新的统一模型测试
if __name__ == "__main__":
    unified_results = run_unified_model_test()
    
'''
def diagnose_nan_values(folder_path):
    """详细诊断NaN值出现的位置"""
    print("NaN Values Diagnostic Report")
    print("="*80)
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    overall_nan_report = {}
    
    for csv_path in csv_files:
        file_name = os.path.basename(csv_path)
        print(f"\n检查文件: {file_name}")
        print("-" * 60)
        
        try:
            # 读取文件
            df = pd.read_csv(csv_path)
            print(f"文件形状: {df.shape}")
            
            # 检查整个文件的NaN情况
            total_cells = df.size
            total_nans = df.isnull().sum().sum()
            
            if total_nans == 0:
                print("✓ 此文件无NaN值")
                overall_nan_report[file_name] = {"total_nans": 0, "details": "No NaN values"}
                continue
            
            print(f"⚠️  发现 {total_nans} 个NaN值 (占比: {total_nans/total_cells*100:.2f}%)")
            
            # 按列统计NaN
            nan_by_column = df.isnull().sum()
            nan_columns = nan_by_column[nan_by_column > 0]
            
            print(f"\n含NaN的列数: {len(nan_columns)}")
            print("每列NaN数量:")
            for col, count in nan_columns.items():
                percentage = count / len(df) * 100
                print(f"  {col}: {count} 个NaN ({percentage:.1f}%)")
            
            # 找出完全为NaN的列
            all_nan_columns = nan_by_column[nan_by_column == len(df)]
            if len(all_nan_columns) > 0:
                print(f"\n完全为NaN的列: {list(all_nan_columns.index)}")
            
            # 找出含NaN的具体行
            nan_rows = df.isnull().any(axis=1)
            nan_row_indices = df.index[nan_rows].tolist()
            
            print(f"\n含NaN的行数: {len(nan_row_indices)}")
            if len(nan_row_indices) <= 10:
                print(f"含NaN的行索引: {nan_row_indices}")
            else:
                print(f"含NaN的行索引(前10个): {nan_row_indices[:10]}...")
            
            # 详细的NaN位置信息（仅显示前几个）
            print(f"\n详细NaN位置(前5个):")
            nan_positions = []
            count = 0
            for idx, row in df.iterrows():
                if row.isnull().any():
                    nan_cols = row.index[row.isnull()].tolist()
                    for col in nan_cols:
                        nan_positions.append((idx, col))
                        print(f"  行 {idx}, 列 '{col}'")
                        count += 1
                        if count >= 5:
                            break
                    if count >= 5:
                        break
            
            if total_nans > 5:
                print(f"  ... 还有 {total_nans - 5} 个NaN值")
            
            # 保存详细信息
            overall_nan_report[file_name] = {
                "total_nans": int(total_nans),
                "total_cells": int(total_cells),
                "nan_percentage": float(total_nans/total_cells*100),
                "nan_columns": dict(nan_columns),
                "all_nan_columns": list(all_nan_columns.index),
                "nan_row_count": len(nan_row_indices),
                "nan_row_indices": nan_row_indices[:20],  # 只保存前20个
                "sample_nan_positions": nan_positions[:10]  # 只保存前10个位置
            }
            
        except Exception as e:
            print(f"❌ 读取文件出错: {e}")
            overall_nan_report[file_name] = {"error": str(e)}
    
    # 生成总结报告
    print("\n" + "="*80)
    print("总结报告")
    print("="*80)
    
    files_with_nan = {k: v for k, v in overall_nan_report.items() 
                     if "total_nans" in v and v["total_nans"] > 0}
    
    if not files_with_nan:
        print("✓ 所有文件都没有NaN值")
    else:
        print(f"发现 {len(files_with_nan)} 个文件含有NaN值:")
        for file_name, info in files_with_nan.items():
            print(f"  {file_name}: {info['total_nans']} 个NaN ({info['nan_percentage']:.2f}%)")
    
    return overall_nan_report

def train_unified_model(folder_path, max_features=100, num_epochs=500):
    """训练一个统一的模型，使用所有文件的数据 - 增强NaN检测"""
    print("Training Unified Model on All Files")
    print("="*60)
    
    # 首先运行NaN诊断
    print("步骤1: NaN值诊断")
    nan_report = diagnose_nan_values(folder_path)
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"\n步骤2: 发现 {len(csv_files)} 个CSV文件")
    
    if not csv_files:
        print("No CSV files found!")
        return None, None, None, None
    
    # 收集所有数据进行特征选择
    all_data = []
    valid_files = []
    
    print("\n步骤3: 加载文件并处理NaN值...")
    for csv_path in csv_files:
        file_name = os.path.basename(csv_path)
        try:
            df = pd.read_csv(csv_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 0:
                numeric_data = df[numeric_cols]
                
                # 检查这个文件的NaN情况
                nan_count = numeric_data.isnull().sum().sum()
                if nan_count > 0:
                    print(f"  ⚠️  {file_name}: 发现 {nan_count} 个NaN值，正在处理...")
                    
                    # 详细显示NaN处理过程
                    before_shape = numeric_data.shape
                    
                    # 删除全NaN的列
                    numeric_data = numeric_data.dropna(axis=1, how='all')
                    if numeric_data.shape[1] < before_shape[1]:
                        print(f"    删除了 {before_shape[1] - numeric_data.shape[1]} 个全NaN列")
                    
                    # 用列均值填充NaN
                    numeric_data_filled = numeric_data.fillna(numeric_data.mean())
                    
                    # 检查是否还有NaN（可能由于整列都是相同值）
                    remaining_nans = numeric_data_filled.isnull().sum().sum()
                    if remaining_nans > 0:
                        print(f"    仍有 {remaining_nans} 个NaN，用0填充")
                        numeric_data_filled = numeric_data_filled.fillna(0)
                    
                    numeric_data = numeric_data_filled
                    print(f"    ✓ NaN处理完成，最终形状: {numeric_data.shape}")
                else:
                    print(f"  ✓ {file_name}: 无NaN值")
                
                all_data.append(numeric_data)
                valid_files.append(csv_path)
                print(f"    加载完成 - 形状: {numeric_data.shape}")
                
        except Exception as e:
            print(f"  ❌ 加载 {file_name} 出错: {e}")
    
    if not all_data:
        print("No valid data files found!")
        return None, None, None, None
    
    # 合并所有数据进行特征选择
    print(f"\n步骤4: 合并数据...")
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"合并后数据形状: {combined_data.shape}")
    
    # 最终的NaN检查
    final_nan_count = combined_data.isnull().sum().sum()
    if final_nan_count > 0:
        print(f"⚠️  合并后仍有 {final_nan_count} 个NaN值")
        print("各列NaN数量:")
        nan_cols = combined_data.isnull().sum()
        for col, count in nan_cols[nan_cols > 0].items():
            print(f"  {col}: {count}")
        
        # 强制处理剩余NaN
        combined_data = combined_data.fillna(0)
        print("✓ 已用0填充所有剩余NaN值")
    else:
        print("✓ 合并后数据无NaN值")
    
    # 继续原来的训练流程...
    print(f"\n步骤5: 特征选择...")
    variances = combined_data.var()
    
    # 检查方差计算结果
    nan_variance_count = variances.isnull().sum()
    if nan_variance_count > 0:
        print(f"⚠️  发现 {nan_variance_count} 个特征的方差为NaN")
        variances = variances.dropna()
    
    top_features = variances.nlargest(min(max_features, len(variances))).index
    print(f"选择了 {len(top_features)} 个特征")
    
    # 使用合并数据训练标准化器
    scaler = StandardScaler()
    combined_scaled = scaler.fit_transform(combined_data[top_features])
    
    # 最终检查标准化后的数据
    if np.isnan(combined_scaled).any():
        print("⚠️  标准化后发现NaN值，正在处理...")
        combined_scaled = np.nan_to_num(combined_scaled, nan=0.0)
        print("✓ 已处理标准化后的NaN值")
    
    # 创建图数据用于训练
    x = torch.tensor(combined_scaled, dtype=torch.float32)
    
    # 最终的tensor检查
    if torch.isnan(x).any():
        print("⚠️  Tensor中发现NaN值，正在处理...")
        x = torch.nan_to_num(x, nan=0.0)
        print("✓ 已处理Tensor中的NaN值")
    
    print("✓ 数据预处理完成，开始训练...")
    
    # 后续训练代码保持不变...
    num_nodes = x.size(0)
    k = min(5, num_nodes-1)
    print(f"Building K-NN graph with k={k}...")
    
    adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
    adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
    edge_index = dense_to_sparse(adj)[0]
    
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
    print(f"\n训练统一模型 {num_epochs} 个epoch...")
    
    for epoch in range(num_epochs):
        gae.train()
        optimizer.zero_grad()
        
        graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
        loss = criterion(reconstructed, graph.x)
        
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        
        if epoch % 1000 == 0:
            print(f'Epoch {epoch:4d} | Loss: {loss.item():.6f}')
    
    print(f"训练完成。最终损失: {losses[-1]:.6f}")
    
    return gae, scaler, top_features, losses

# 在主函数中调用诊断
def run_unified_model_test():
    """运行统一模型测试的示例函数"""
    folder_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all/GABA_all/day90_GABA"
    save_path = "/home/featurize/work/ylx/MEA/overfitting/"
    
    # 使用统一模型进行测试
    unified_results = test_reconstruction_unified_model(
        folder_path=folder_path,
        max_features=100,
        num_epochs=1000,
        save_plots=True
    )
    
    # ...existing code...
    return unified_results
    
'''