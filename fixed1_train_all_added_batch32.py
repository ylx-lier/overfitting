class ImprovedBatchProcessor:
    """改进的批量处理器 - 保持重建效果的同时优化速度"""
    
    def __init__(self, root_path, max_features_ratio=1.0, max_features_limit=None, 
                 num_epochs=500, save_plots=True, early_stopping_patience=100):
        self.root_path = root_path
        self.max_features_ratio = max_features_ratio
        self.max_features_limit = max_features_limit
        self.num_epochs = num_epochs
        self.save_plots = save_plots
        self.early_stopping_patience = early_stopping_patience
        self.results = {}
        self.global_summary = {}
        
    def test_reconstruction_single_file_improved(self, csv_path):
        """改进的单文件重建测试 - 保持原有效果"""
        start_time = time.time()
        
        # 读取数据
        df = pd.read_csv(csv_path)
        
        # 预处理（保持原有逻辑）
        data_scaled, selected_features, scaler, used_features, total_features = self.preprocess_data(df)
        
        # 创建完整图数据（不切分）
        x = torch.tensor(data_scaled, dtype=torch.float32)
        num_nodes = x.size(0)
        
        # 保持原有的K-NN设置
        k = min(10, num_nodes-1)
        adj_sparse = kneighbors_graph(x.numpy(), n_neighbors=k, mode='connectivity')
        adj = torch.tensor(adj_sparse.toarray(), dtype=torch.float32)
        edge_index = dense_to_sparse(adj)[0]
        
        graph = Data(x=x, edge_index=edge_index)
        
        # 保持原有模型复杂度
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_dim = x.size(1)
        gae = SimpleGraphAutoEncoder(
            input_dim, 
            hidden_channels=128,  # 保持原有复杂度
            embedding_dim=64
        ).to(device)
        
        # 优化训练设置
        optimizer = optim.Adam(gae.parameters(), lr=0.001)  # 保持原有学习率
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50)
        
        # 训练（添加早停但保持单图训练）
        graph = graph.to(device)
        batch = torch.zeros(graph.x.size(0), dtype=torch.long).to(device)
        
        losses = []
        best_loss = float('inf')
        patience_counter = 0
        
        print(f"    Training full graph with {num_nodes} nodes, {x.size(1)} features")
        
        for epoch in range(self.num_epochs):
            gae.train()
            optimizer.zero_grad()
            
            graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
            loss = criterion(reconstructed, graph.x)
            
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            
            # 学习率调度
            scheduler.step(loss.item())
            
            # 早停检查
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= self.early_stopping_patience:
                print(f"    Early stopping at epoch {epoch}")
                break
                
            if epoch % 500 == 0:  # 减少打印频率
                print(f"    Epoch {epoch:4d} | Loss: {loss.item():.6f}")
        
        # 最终评估
        gae.eval()
        with torch.no_grad():
            graph_embedding, reconstructed = gae(graph.x, graph.edge_index, batch)
            final_loss = criterion(reconstructed, graph.x)
            
            original = graph.x.cpu().numpy()
            reconstructed_np = reconstructed.cpu().numpy()
            
            # 计算指标（保持原有计算方式）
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
                'epochs_trained': len(losses),
                'early_stopped': len(losses) < self.num_epochs
            }
    
    # 其他方法保持不变，只是调用改进的训练函数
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
                # 使用改进的训练方法
                result = self.test_reconstruction_single_file_improved(csv_path)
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

# 使用改进版本
def main():
    processor = ImprovedBatchProcessor(
        root_path="/home/featurize/work/ylx/MEA/data/calcium_data_all",
        max_features_ratio=1.0,      # 保持使用全部特征
        max_features_limit=5000,     # 适当限制
        num_epochs=5000,             # 减少epochs但保持效果
        early_stopping_patience=200, # 更宽松的早停
        save_plots=True
    )
    
    results = processor.run_batch_processing()
    return processor, results