# -*- coding: utf-8 -*-
"""
模型加载和使用示例
演示如何加载训练好的STGCN模型进行预测
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

# 添加参考代码路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'STGCN-Terrorism-Risk-Prediction', 'Prediction_part'))

# 导入模型类
from stgcn import LSTM, STGCN_LSTM, STGCN_Attention
from utils import scaled_laplacian, cheb_poly

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ==================== 加载模型示例 ====================

def load_trained_model(model_path, Lk=None):
    """
    加载训练好的模型
    
    参数:
        model_path: 模型文件路径 (如 '结果模型/STGCN_LSTM_n_pred_1_Exp2_W_post.pt')
        Lk: Laplacian矩阵 (STGCN模型需要)
    
    返回:
        model: 加载好的模型
        checkpoint: 完整的检查点信息
    """
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)
    
    # 提取配置
    model_name = checkpoint['model_name']
    config = checkpoint['config']
    
    print(f"\n加载模型: {model_name}")
    print(f"实验场景: {checkpoint['scenario']}")
    print(f"预测范围: {checkpoint['n_pred']} 周")
    print(f"F1分数: {checkpoint['metrics']['f1']:.4f}")
    print(f"AUC: {checkpoint['metrics']['auc']:.4f}")
    
    # 重建模型
    if model_name == 'LSTM':
        model = LSTM(
            batch_size=config['batch_size'],
            n_vertice=config['n_vertice'],
            n_his=config['n_his']
        ).to(device)
    
    elif model_name == 'STGCN_LSTM':
        if Lk is None:
            raise ValueError("STGCN_LSTM需要提供Laplacian矩阵(Lk)")
        model = STGCN_LSTM(
            ks=config['Ks'],
            kt=config['Kt'],
            bs=config['blocks'],
            T=config['n_his'],
            n=config['n_vertice'],
            Lk=Lk,
            p=config['drop_prob'],
            batch_size=config['batch_size'],
            n_vertice=config['n_vertice'],
            n_his=config['n_his']
        ).to(device)
    
    elif model_name == 'STGCN_Attention':
        if Lk is None:
            raise ValueError("STGCN_Attention需要提供Laplacian矩阵(Lk)")
        model = STGCN_Attention(
            ks=config['Ks'],
            kt=config['Kt'],
            bs=config['blocks'],
            T=config['n_his'],
            n=config['n_vertice'],
            Lk=Lk,
            p=config['drop_prob'],
            batch_size=config['batch_size'],
            n_vertice=config['n_vertice'],
            n_his=config['n_his']
        ).to(device)
    
    else:
        raise ValueError(f"未知模型类型: {model_name}")
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 设置为评估模式
    
    print("✓ 模型加载完成")
    
    return model, checkpoint


def predict_with_model(model, X_data):
    """
    使用模型进行预测
    
    参数:
        model: 训练好的模型
        X_data: 输入数据，形状 (batch, 1, n_his, n_vertice)
    
    返回:
        predictions: 预测结果 (概率)
        binary_predictions: 二元预测 (0/1)
    """
    model.eval()
    
    with torch.no_grad():
        # 前向传播
        if isinstance(model, LSTM):
            y_pred = model(X_data)
        else:
            y_pred = model(X_data).view(X_data.shape[0], -1)
        
        # 应用sigmoid得到概率
        predictions = torch.sigmoid(y_pred).cpu().numpy()
        
        # 转为二元预测
        binary_predictions = (predictions >= 0.5).astype(int)
    
    return predictions, binary_predictions


# ==================== 使用示例 ====================

if __name__ == '__main__':
    print("="*60)
    print("模型加载和预测示例")
    print("="*60)
    
    # 1. 加载空间融合矩阵（STGCN模型需要）
    print("\n步骤1: 加载空间融合矩阵...")
    data_dir = os.path.join(os.path.dirname(__file__), '训练数据')
    W_post = pd.read_csv(os.path.join(data_dir, 'fusion_matrix_post_coup.csv'), 
                         index_col=0).values.astype(np.float32)
    
    # 计算Laplacian
    L_post = scaled_laplacian(W_post)
    Lk_post = cheb_poly(L_post, Ks=3)
    Lk_post = torch.Tensor(Lk_post.astype(np.float32)).to(device)
    print(f"Laplacian矩阵形状: {Lk_post.shape}")
    
    # 2. 加载模型
    print("\n步骤2: 加载训练好的模型...")
    model_dir = os.path.join(os.path.dirname(__file__), '结果模型')
    
    # 示例：加载冠军模型（实时地图版本）
    # 注意：模型文件名会根据实际训练结果而定，这里是示例
    model_files = [
        'STGCN_LSTM_n_pred_1_Exp2_W_post.pt',
        'STGCN_Attention_n_pred_1_Exp2_W_post.pt',
    ]
    
    # 查找可用的模型文件
    available_models = []
    if os.path.exists(model_dir):
        available_models = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
    
    if not available_models:
        print("\n⚠️  未找到训练好的模型文件")
        print("请先运行 train_stgcn_myanmar.py 完成训练")
        sys.exit(0)
    
    print(f"\n找到 {len(available_models)} 个模型文件:")
    for i, model_file in enumerate(available_models, 1):
        print(f"  {i}. {model_file}")
    
    # 加载第一个模型作为示例
    model_path = os.path.join(model_dir, available_models[0])
    
    try:
        model, checkpoint = load_trained_model(model_path, Lk=Lk_post)
    except Exception as e:
        print(f"\n加载模型出错: {e}")
        print("提示: LSTM模型不需要Lk参数")
        # 如果是LSTM模型，重新加载不传Lk
        if 'LSTM' in available_models[0] and 'STGCN' not in available_models[0]:
            model, checkpoint = load_trained_model(model_path, Lk=None)
    
    # 3. 准备测试数据（示例：使用随机数据）
    print("\n步骤3: 准备测试数据...")
    n_his = checkpoint['config']['n_his']
    n_vertice = checkpoint['config']['n_vertice']
    
    # 创建示例数据（实际使用时，应该加载真实数据）
    X_test_sample = torch.randn(5, 1, n_his, n_vertice).to(device)
    print(f"测试数据形状: {X_test_sample.shape}")
    print("(实际使用时，请加载真实的Vt数据)")
    
    # 4. 使用模型预测
    print("\n步骤4: 进行预测...")
    predictions, binary_predictions = predict_with_model(model, X_test_sample)
    
    print(f"\n预测结果 (前3个样本):")
    print(f"概率值:\n{predictions[:3]}")
    print(f"\n二元预测 (0=无风险, 1=有风险):\n{binary_predictions[:3]}")
    
    # 5. 查看模型信息
    print("\n" + "="*60)
    print("模型详细信息")
    print("="*60)
    print(f"模型名称: {checkpoint['model_name']}")
    print(f"实验场景: {checkpoint['scenario']}")
    print(f"预测范围: {checkpoint['n_pred']} 周")
    print(f"\n配置参数:")
    for key, value in checkpoint['config'].items():
        print(f"  {key}: {value}")
    print(f"\n性能指标:")
    for key, value in checkpoint['metrics'].items():
        print(f"  {key}: {value:.4f}")
    
    print("\n" + "="*60)
    print("示例运行完成！")
    print("="*60)
    print("\n💡 提示:")
    print("1. 加载真实的Vt测试数据进行预测")
    print("2. 对比不同模型的预测结果")
    print("3. 分析模型在各省邦的预测准确性")

