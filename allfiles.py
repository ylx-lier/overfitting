import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from typing import List, Tuple
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraphAutoEncoder(nn.Module):
    """图自编码器"""
    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int):
        super(GraphAutoEncoder, self).__init__()
        
        # Encoder
        self.encoder_conv1 = GCNConv(input_dim, hidden_dim)
        self.encoder_conv2 = GCNConv(hidden_dim, embedding_dim)
        
        # Decoder
        self.decoder_conv1 = GCNConv(embedding_dim, hidden_dim)
        self.decoder_conv2 = GCNConv(hidden_dim, input_dim)
        
        self.dropout = nn.Dropout(0.2)
        
    def encode(self, x, edge_index, batch):
        """编码器：将图编码为embedding"""
        h = F.relu(self.encoder_conv1(x, edge_index))
        h = self.dropout(h)
        h = self.encoder_conv2(h, edge_index)
        
        # 对每个图进行全局平均池化，得到图级别的embedding
        graph_embedding = global_mean_pool(h, batch)
        return graph_embedding
    
    def decode(self, z, edge_index):
        """解码器：从embedding重构节点特征"""
        h = F.relu(self.decoder_conv1(z, edge_index))
        h = self.dropout(h)
        h = self.decoder_conv2(h, edge_index)
        return h
    
    def forward(self, x, edge_index, batch):
        """前向传播"""
        # 编码得到图embedding
        graph_embedding = self.encode(x, edge_index, batch)
        
        # 为解码准备：将图embedding扩展回节点级别
        num_nodes_per_graph = torch.bincount(batch)
        z_expanded = []
        start_idx = 0
        for i, num_nodes in enumerate(num_nodes_per_graph):
            z_graph = graph_embedding[i].unsqueeze(0).repeat(num_nodes, 1)
            z_expanded.append(z_graph)
        z_expanded = torch.cat(z_expanded, dim=0)
        
        # 解码重构节点特征
        reconstructed = self.decode(z_expanded, edge_index)
        
        return graph_embedding, reconstructed

def load_and_process_data(data_dir: str) -> Tuple[List[Data], List[int]]:
    """
    加载并处理数据
    
    Args:
        data_dir: 数据目录路径
        
    Returns:
        graphs: 图数据列表
        labels: 标签列表
    """
    graphs = []
    labels = []
    
    # 遍历每个任务文件夹
    for task_folder in os.listdir(data_dir):
        task_path = os.path.join(data_dir, task_folder)
        if not os.path.isdir(task_path):
            continue
            
        logger.info(f"Processing task folder: {task_folder}")
        
        # 遍历文件夹中的CSV文件
        for filename in os.listdir(task_path):
            if not filename.endswith('.csv'):
                continue
                
            file_path = os.path.join(task_path, filename)
            
            # 根据文件名确定标签：包含"ACM"为1，否则为0
            if "ACM" in filename:
                label = 1
            else:
                label = 0
            
            try:
                # 读取CSV文件
                df = pd.read_csv(file_path)
                
                if df.empty:
                    logger.warning(f"Empty file: {filename}")
                    continue
                
                # 预处理数据
                # 假设CSV文件包含节点特征，每行代表一个节点
                node_features = df.values.astype(np.float32)
                
                # 标准化特征
                scaler = StandardScaler()
                node_features = scaler.fit_transform(node_features)
                
                # 创建全连接图（两两连接）
                num_nodes = node_features.shape[0]
                if num_nodes < 2:
                    logger.warning(f"Not enough nodes in {filename}")
                    continue
                
                # 生成全连接边
                edge_list = []
                for i in range(num_nodes):
                    for j in range(i + 1, num_nodes):
                        edge_list.append([i, j])
                        edge_list.append([j, i])  # 无向图，添加反向边
                
                edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
                
                # 创建图数据
                graph = Data(
                    x=torch.tensor(node_features, dtype=torch.float),
                    edge_index=edge_index
                )
                
                graphs.append(graph)
                labels.append(label)
                
                logger.info(f"Processed {filename}: {num_nodes} nodes, label={label}")
                
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
                continue
    
    logger.info(f"Total processed: {len(graphs)} graphs")
    logger.info(f"Label distribution: {np.bincount(labels)}")
    
    return graphs, labels


def train_gae(model, data_loader, optimizer, device, num_epochs=100):
    """
    训练图自编码器
    
    Args:
        model: GAE模型
        data_loader: 数据加载器
        optimizer: 优化器
        device: 设备
        num_epochs: 训练轮数
    """
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for batch in data_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # 前向传播
            graph_embedding, reconstructed = model(batch.x, batch.edge_index, batch.batch)
            
            # 重构损失
            reconstruction_loss = F.mse_loss(reconstructed, batch.x)
            
            # 反向传播
            reconstruction_loss.backward()
            optimizer.step()
            
            total_loss += reconstruction_loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        if (epoch + 1) % 20 == 0:
            logger.info(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

def extract_embeddings(model, data_loader, device):
    """
    提取图嵌入
    
    Args:
        model: 训练好的GAE模型
        data_loader: 数据加载器
        device: 设备
        
    Returns:
        embeddings: 图嵌入矩阵
    """
    model.eval()
    embeddings = []
    
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            graph_embedding, _ = model(batch.x, batch.edge_index, batch.batch)
            embeddings.append(graph_embedding.cpu().numpy())
    
    return np.vstack(embeddings)

def train_xgboost_classifier(embeddings, labels):
    """
    训练XGBoost分类器
    
    Args:
        embeddings: 图嵌入特征
        labels: 标签
        
    Returns:
        classifier: 训练好的分类器
        metrics: 评估指标
    """
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # 训练XGBoost分类器
    classifier = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    classifier.fit(X_train, y_train)
    
    # 预测
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)[:, 1]
    
    # 计算评估指标
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return classifier, metrics

def main():
    """主函数"""
    # 设置参数
    data_dir = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 模型参数
    hidden_dim = 64
    embedding_dim = 32
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 100
    
    logger.info("Loading and processing data...")
    
    # 加载数据
    graphs, labels = load_and_process_data(data_dir)
    
    if len(graphs) == 0:
        logger.error("No valid graphs found!")
        return
    
    # 获取输入维度
    input_dim = graphs[0].x.shape[1]
    
    # 创建数据加载器
    data_loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)
    
    # 第一步：训练GAE
    logger.info("Step 1: Training Graph AutoEncoder...")
    
    # 初始化模型
    model = GraphAutoEncoder(input_dim, hidden_dim, embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # 训练GAE
    train_gae(model, data_loader, optimizer, device, num_epochs)
    
    # 第二步：提取嵌入并训练分类器
    logger.info("Step 2: Extracting embeddings and training classifier...")
    
    # 提取嵌入
    embeddings = extract_embeddings(model, data_loader, device)
    
    # 训练XGBoost分类器
    classifier, metrics = train_xgboost_classifier(embeddings, labels)
    
    # 输出结果
    logger.info("Classification Results:")
    for metric_name, value in metrics.items():
        logger.info(f"{metric_name.capitalize()}: {value:.4f}")
    
    # 保存模型
    torch.save(model.state_dict(), 'gae_model.pth')
    classifier.save_model('xgboost_classifier.model')
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()