import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from tqdm import tqdm
import csv

# 修复中文字体支持
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def get_csv_columns_fast(file_path):
    """快速获取CSV文件列数，不使用pandas"""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            # 只读取第一行
            first_line = f.readline().strip()
            if not first_line:
                return 0
            # 简单计算逗号数量+1
            return first_line.count(',') + 1
    except:
        try:
            # 备用方案：使用csv模块
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.reader(f)
                first_row = next(reader, [])
                return len(first_row)
        except:
            return 0

def analyze_csv_columns():
    # 指定路径
    data_path = "/home/featurize/work/ylx/MEA/data/calcium_data_all"
    
    # 递归获取所有CSV文件（包括子文件夹）
    csv_files = glob.glob(os.path.join(data_path, "**", "*.csv"), recursive=True)
    
    if not csv_files:
        print(f"在路径 {data_path} 及其子文件夹下没有找到CSV文件")
        return
    
    # 存储每个文件的列数
    column_counts = []
    file_info = []
    
    print(f"找到 {len(csv_files)} 个CSV文件，正在分析...")
    
    # 单线程处理，但使用更快的文件读取方法
    for file_path in tqdm(csv_files, desc="分析CSV文件", unit="文件", colour="green"):
        num_columns = get_csv_columns_fast(file_path)
        
        if num_columns > 0:
            column_counts.append(num_columns)
            relative_path = os.path.relpath(file_path, data_path)
            file_info.append((relative_path, num_columns))
        else:
            tqdm.write(f"无法读取文件: {file_path}")
    
    if not column_counts:
        print("没有成功读取任何CSV文件")
        return
    
    # 打印统计信息
    print(f"\n统计信息:")
    print(f"总文件数: {len(column_counts)}")
    print(f"最小列数: {min(column_counts)}")
    print(f"最大列数: {max(column_counts)}")
    print(f"平均列数: {sum(column_counts)/len(column_counts):.2f}")
    
    # 按子文件夹分组统计
    folder_stats = {}
    for relative_path, cols in file_info:
        folder = os.path.dirname(relative_path) if os.path.dirname(relative_path) else "根目录"
        if folder not in folder_stats:
            folder_stats[folder] = []
        folder_stats[folder].append(cols)
    
    print(f"\n各子文件夹统计:")
    for folder, cols in folder_stats.items():
        print(f"{folder}: {len(cols)} 个文件, 列数范围 {min(cols)}-{max(cols)}")
    
    # 创建直方图 - 使用英文标题避免字体问题
    print("\n正在生成直方图...")
    plt.figure(figsize=(12, 8))
    
    # 绘制直方图
    plt.hist(column_counts, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    
    # 使用英文标题避免字体警告
    plt.title('CSV Files Column Count Distribution (All Subfolders)', fontsize=16, fontweight='bold')
    plt.xlabel('Number of Columns', fontsize=12)
    plt.ylabel('Number of Files', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息到图上
    stats_text = f'Total Files: {len(column_counts)}\nMin Columns: {min(column_counts)}\nMax Columns: {max(column_counts)}\nAvg Columns: {sum(column_counts)/len(column_counts):.2f}'
    plt.text(0.7, 0.7, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
             fontsize=10)
    
    plt.tight_layout()
    
    # 保存图片到文件
    output_file = '/home/featurize/work/ylx/MEA/overfitting/csv_columns_distribution.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"图片已保存到: {output_file}")
    
    # 尝试显示图片
    try:
        plt.show()
    except Exception as e:
        print(f"无法显示图片: {e}")
        print(f"请查看保存的图片文件: {output_file}")
    
    # 显示前10个文件的详细信息
    print(f"\n前10个文件的列数信息:")
    for i, (relative_path, cols) in enumerate(file_info[:10]):
        print(f"{i+1:2d}. {relative_path}: {cols} 列")
    
    if len(file_info) > 10:
        print(f"... (还有 {len(file_info)-10} 个文件)")

# 运行分析
if __name__ == "__main__":
    analyze_csv_columns()