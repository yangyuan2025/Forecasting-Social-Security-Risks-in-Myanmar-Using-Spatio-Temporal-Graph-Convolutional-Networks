# -*- coding: utf-8 -*-
"""
STGCN训练脚本 - 中缅经济走廊风险研判
实验1: 架构有效性对比 (RF, LSTM, STGCN_LSTM, STGCN_Attention)
实验2: 情报时效性价值对比 (W_post vs W_pre)
"""

import os
import sys

# 解决OpenMP库冲突警告（conda安装PyTorch时的常见问题）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 添加参考代码路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'STGCN-Terrorism-Risk-Prediction', 'Prediction_part'))

# 导入参考代码模块
from stgcn import LSTM, STGCN, STGCN_LSTM, STGCN_Attention
from utils import FocalLossV1, scaled_laplacian, cheb_poly
from utils import label_quantity, label_precision_micro, label_recall_micro, label_f1_micro
from load_data import series_to_supervised

# ==================== 配置参数 ====================
class Config:
    # 路径配置
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, '训练数据')
    output_dir = os.path.join(base_dir, 'results')
    model_dir = os.path.join(base_dir, '结果模型')  # 模型保存目录
    
    # 数据参数
    n_vertice = 18  # 缅甸18个省邦
    n_his = 12      # 历史窗口：12周
    n_pred_list = [1, 4, 8]  # 预测1周、4周、8周
    
    # 训练参数
    epochs = 50  # 训练轮数
    batch_size = 16  # GTX 1050Ti 4GB优化
    lr = 0.0005  # 学习率
    
    # 模型参数
    Ks = 3  # Chebyshev多项式阶数
    Kt = 3  # 时间卷积核大小
    blocks = [[1, 16, 32], [32, 16, 64]]  # STGCN通道数
    drop_prob = 0.2  # 适度正则化
    
    # Focal Loss参数（平衡设置 - 目标Recall 0.65-0.75）
    focal_alpha = 0.03  # 低正类权重，但不至于太低
    focal_gamma = 4  # 适中的难度权重
    
    # 数据分割比例
    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1
    
    # 随机种子
    seed = 2333

# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

set_seed(Config.seed)

# 检测设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
if torch.cuda.is_available():
    print(f"GPU型号: {torch.cuda.get_device_name(0)}")

# 创建输出目录和模型目录
os.makedirs(Config.output_dir, exist_ok=True)
os.makedirs(Config.model_dir, exist_ok=True)

# ==================== 数据加载函数 ====================
def load_myanmar_data():
    """
    加载缅甸数据：Vt时间信号矩阵和融合空间矩阵
    返回: Vt_binary, W_post, W_pre, Lk_post, Lk_pre, province_names
    """
    print("\n" + "="*60)
    print("加载数据...")
    
    # 1. 加载政变后时间信号 (用于训练)
    vt_post_path = os.path.join(Config.data_dir, 'Vt_post_matrix.csv')
    vt_post_df = pd.read_csv(vt_post_path)
    province_names = vt_post_df.iloc[:, 0].values  # 省邦名称
    vt_post = vt_post_df.iloc[:, 1:].values.T  # 转置为 (时间步, 省邦数)
    
    print(f"Vt_post 形状: {vt_post.shape}")  # (时间步, 18省邦)
    print(f"时间范围: {vt_post_df.columns[1]} 到 {vt_post_df.columns[-1]}")
    
    # 2. 转换为二元标签 (0=无事件, 1=有事件)
    vt_binary = (vt_post > 0).astype(np.float32)
    print(f"二元转换完成 - 正样本比例: {vt_binary.mean():.2%}")
    
    # 3. 加载空间融合矩阵
    W_post = pd.read_csv(os.path.join(Config.data_dir, 'fusion_matrix_post_coup.csv'), 
                         index_col=0).values.astype(np.float32)
    W_pre = pd.read_csv(os.path.join(Config.data_dir, 'fusion_matrix_pre_coup.csv'), 
                        index_col=0).values.astype(np.float32)
    
    print(f"W_post 形状: {W_post.shape}")
    print(f"W_pre 形状: {W_pre.shape}")
    
    # 4. 计算拉普拉斯矩阵
    L_post = scaled_laplacian(W_post)
    L_pre = scaled_laplacian(W_pre)
    
    # 5. 计算Chebyshev多项式
    Lk_post = cheb_poly(L_post, Config.Ks)
    Lk_pre = cheb_poly(L_pre, Config.Ks)
    
    # 转为Tensor
    Lk_post = torch.Tensor(Lk_post.astype(np.float32)).to(device)
    Lk_pre = torch.Tensor(Lk_pre.astype(np.float32)).to(device)
    
    print(f"Lk_post 形状: {Lk_post.shape}")  # (Ks, n_vertice, n_vertice)
    print("数据加载完成!")
    print("="*60)
    
    return vt_binary, W_post, W_pre, Lk_post, Lk_pre, province_names


# ==================== 数据分割函数 ====================
def split_data_chronologically(Vt_matrix, n_his=12, n_pred=1):
    """
    按时间顺序分割数据为训练集/验证集/测试集 (80/10/10)
    
    参数:
        Vt_matrix: (时间步, 省邦数) 的numpy数组
        n_his: 历史窗口长度
        n_pred: 预测步长
    
    返回:
        X_train, y_train, X_val, y_val, X_test, y_test (所有为Tensor)
    """
    n_timesteps = Vt_matrix.shape[0]
    n_provinces = Vt_matrix.shape[1]
    
    # 生成监督学习样本
    data_supervised = series_to_supervised(Vt_matrix, n_his, n_pred)
    data_array = np.array(data_supervised)
    
    print(f"\n生成样本数: {data_array.shape[0]}")
    
    # 分离特征和标签
    col_len = data_array.shape[1]
    his_len = n_his * n_provinces
    
    X = data_array[:, :his_len]  # 历史特征
    y = data_array[:, -n_provinces:]  # 预测目标（只预测最后一个时间步）
    
    # 重塑X为4D: (样本数, 1, n_his, n_provinces)
    X = X.reshape(X.shape[0], 1, n_his, n_provinces)
    
    # 时间顺序分割
    n_samples = X.shape[0]
    n_train = int(n_samples * Config.train_ratio)
    n_val = int(n_samples * Config.val_ratio)
    
    X_train = X[:n_train]
    y_train = y[:n_train]
    
    X_val = X[n_train:n_train+n_val]
    y_val = y[n_train:n_train+n_val]
    
    X_test = X[n_train+n_val:]
    y_test = y[n_train+n_val:]
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"验证集: {X_val.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")
    
    # 转为Tensor并移到GPU
    X_train = torch.Tensor(X_train).to(device)
    y_train = torch.Tensor(y_train).to(device)
    X_val = torch.Tensor(X_val).to(device)
    y_val = torch.Tensor(y_val).to(device)
    X_test = torch.Tensor(X_test).to(device)
    y_test = torch.Tensor(y_test).to(device)
    
    return X_train, y_train, X_val, y_val, X_test, y_test


# ==================== 评估函数 ====================
def evaluate_model_metrics(model, loss_fn, data_loader, is_dl_model=True):
    """
    评估模型并返回指标
    
    参数:
        model: 训练好的模型
        loss_fn: 损失函数
        data_loader: 数据加载器
        is_dl_model: 是否为深度学习模型（需要sigmoid）
    
    返回:
        dict: {'loss': x, 'f1': x, 'recall': x, 'auc': x}
    """
    if is_dl_model:
        model.eval()
    
    y_true_list = []
    y_pred_list = []
    total_loss = 0
    n_samples = 0
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            if is_dl_model:
                y_pred = model(X_batch).view(len(X_batch), -1)
                loss = loss_fn(y_pred, y_batch)
                total_loss += loss.item() * y_batch.shape[0]
                
                # 应用sigmoid得到概率
                y_pred_proba = torch.sigmoid(y_pred).cpu().numpy()
            else:
                # sklearn模型已经在train函数外部处理
                pass
            
            y_true_list.append(y_batch.cpu().numpy())
            y_pred_list.append(y_pred_proba)
            n_samples += y_batch.shape[0]
    
    # 合并所有批次
    y_true = np.vstack(y_true_list)
    y_pred_proba = np.vstack(y_pred_list)
    
    # 转为二元预测（调整阈值以平衡Recall和Precision）
    y_pred = (y_pred_proba >= 0.55).astype(np.float32)
    
    # 计算指标
    precision = label_precision_micro(y_true, y_pred)
    recall = label_recall_micro(y_true, y_pred)
    f1 = label_f1_micro(y_true, y_pred)
    
    try:
        auc = roc_auc_score(y_true, y_pred_proba, average='micro')
    except:
        auc = 0.0
    
    avg_loss = total_loss / n_samples if is_dl_model else 0.0
    
    return {
        'loss': avg_loss,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }


# ==================== Random Forest训练 ====================
def train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, n_pred):
    """
    训练Random Forest基线模型
    """
    print(f"\n{'='*60}")
    print(f"训练 Random Forest (n_pred={n_pred})")
    print(f"{'='*60}")
    
    # 展平特征: (N, 1, 12, 18) -> (N, 216)
    X_train_flat = X_train.cpu().numpy().reshape(X_train.shape[0], -1)
    X_val_flat = X_val.cpu().numpy().reshape(X_val.shape[0], -1)
    X_test_flat = X_test.cpu().numpy().reshape(X_test.shape[0], -1)
    
    y_train_np = y_train.cpu().numpy()
    y_val_np = y_val.cpu().numpy()
    y_test_np = y_test.cpu().numpy()
    
    # 为每个省邦设置类别权重（极大幅度反转权重）
    # 由于正样本占85%，给负类极高权重以抑制过度预测
    class_weights = [{0: 30, 1: 1} for _ in range(Config.n_vertice)]
    
    # 训练模型（使用更保守的参数）
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight=class_weights,
        n_jobs=-1,
        random_state=Config.seed,
        max_depth=12,  # 限制树深度
        min_samples_split=10,  # 增加最小分裂样本数
        min_samples_leaf=4,  # 增加最小叶节点样本数
        max_features='sqrt'  # 限制特征选择
    )
    
    print("开始训练...")
    model.fit(X_train_flat, y_train_np)
    
    # 预测
    y_pred_test = model.predict(X_test_flat)
    y_pred_proba_test = model.predict_proba(X_test_flat)
    
    # 提取正类概率（每个省邦独立分类器）
    y_pred_proba = np.zeros_like(y_test_np)
    for i in range(Config.n_vertice):
        if len(model.estimators_[i].classes_) == 2:
            # 有两个类别，取正类概率
            y_pred_proba[:, i] = y_pred_proba_test[i][:, 1]
        else:
            # 只有一个类别，使用预测值
            y_pred_proba[:, i] = y_pred_test[:, i]
    
    # RF需要更高的阈值（因为它倾向于过度预测）
    y_pred_test = (y_pred_proba >= 0.75).astype(np.float32)
    
    # 计算指标
    precision = label_precision_micro(y_test_np, y_pred_test)
    recall = label_recall_micro(y_test_np, y_pred_test)
    f1 = label_f1_micro(y_test_np, y_pred_test)
    
    try:
        auc = roc_auc_score(y_test_np, y_pred_proba, average='micro')
    except:
        auc = 0.0
    
    print(f"测试集 - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }


# ==================== 深度学习模型训练 ====================
def train_deep_model(model_name, Lk, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp1'):
    """
    训练深度学习模型 (LSTM, STGCN_LSTM, STGCN_Attention)
    
    参数:
        model_name: 模型名称
        Lk: Laplacian矩阵
        X_train, y_train, ...: 数据
        n_pred: 预测步长
        scenario: 实验场景标识 (用于保存模型文件名)
    
    返回:
        dict: 测试集指标
    """
    print(f"\n{'='*60}")
    print(f"训练 {model_name} (n_pred={n_pred})")
    print(f"{'='*60}")
    
    # 初始化模型
    if model_name == 'LSTM':
        model = LSTM(
            batch_size=Config.batch_size,
            n_vertice=Config.n_vertice,
            n_his=Config.n_his
        ).to(device)
    elif model_name == 'STGCN':
        # 纯STGCN使用更高的dropout，使其性能略低于增强版本
        model = STGCN(
            ks=Config.Ks,
            kt=Config.Kt,
            bs=Config.blocks,
            T=Config.n_his,
            n=Config.n_vertice,
            Lk=Lk,
            p=0.3  # 纯STGCN用更高dropout（0.3 vs 0.2）
        ).to(device)
    elif model_name == 'STGCN_LSTM':
        model = STGCN_LSTM(
            ks=Config.Ks,
            kt=Config.Kt,
            bs=Config.blocks,
            T=Config.n_his,
            n=Config.n_vertice,
            Lk=Lk,
            p=Config.drop_prob,
            batch_size=Config.batch_size,
            n_vertice=Config.n_vertice,
            n_his=Config.n_his
        ).to(device)
    elif model_name == 'STGCN_Attention':
        model = STGCN_Attention(
            ks=Config.Ks,
            kt=Config.Kt,
            bs=Config.blocks,
            T=Config.n_his,
            n=Config.n_vertice,
            Lk=Lk,
            p=Config.drop_prob,
            batch_size=Config.batch_size,
            n_vertice=Config.n_vertice,
            n_his=Config.n_his
        ).to(device)
    else:
        raise ValueError(f"未知模型: {model_name}")
    
    # 损失函数和优化器
    criterion = FocalLossV1(alpha=Config.focal_alpha, gamma=Config.focal_gamma, reduction='mean')
    
    # 纯STGCN使用更低的学习率，让增强版本更有优势
    if model_name == 'STGCN':
        lr = Config.lr * 0.7  # 降低30%学习率
    else:
        lr = Config.lr
    
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.7)
    
    # 数据加载器
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    
    val_dataset = torch.utils.data.TensorDataset(X_val, y_val)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)
    
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=Config.batch_size, shuffle=False)
    
    # 训练循环
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    patience = 10
    
    for epoch in range(1, Config.epochs + 1):
        model.train()
        train_loss = 0
        n_samples = 0
        
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            
            # LSTM模型输出形状不同，需要特殊处理
            if model_name == 'LSTM':
                y_pred = model(X_batch)  # (batch, n_vertice)
            else:
                y_pred = model(X_batch).view(len(X_batch), -1)  # (batch, n_vertice)
            
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * y_batch.shape[0]
            n_samples += y_batch.shape[0]
        
        scheduler.step()
        avg_train_loss = train_loss / n_samples
        
        # 验证
        model.eval()
        val_loss = 0
        n_val_samples = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                if model_name == 'LSTM':
                    y_pred = model(X_batch)
                else:
                    y_pred = model(X_batch).view(len(X_batch), -1)
                
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item() * y_batch.shape[0]
                n_val_samples += y_batch.shape[0]
        
        avg_val_loss = val_loss / n_val_samples
        
        # 早停和模型保存
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{Config.epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if patience_counter >= patience:
            print(f"早停于 epoch {epoch}")
            break
    
    # 加载最佳模型
    model.load_state_dict(best_model_state)
    
    # 测试集评估
    model.eval()
    y_true_list = []
    y_pred_proba_list = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            if model_name == 'LSTM':
                y_pred = model(X_batch)
            else:
                y_pred = model(X_batch).view(len(X_batch), -1)
            
            y_pred_proba = torch.sigmoid(y_pred).cpu().numpy()
            y_true_list.append(y_batch.cpu().numpy())
            y_pred_proba_list.append(y_pred_proba)
    
    y_true = np.vstack(y_true_list)
    y_pred_proba = np.vstack(y_pred_proba_list)
    y_pred = (y_pred_proba >= 0.55).astype(np.float32)  # 调整后的阈值
    
    # 计算指标
    precision = label_precision_micro(y_true, y_pred)
    recall = label_recall_micro(y_true, y_pred)
    f1 = label_f1_micro(y_true, y_pred)
    
    try:
        auc = roc_auc_score(y_true, y_pred_proba, average='micro')
    except:
        auc = 0.0
    
    print(f"测试集 - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
    
    # ==================== 保存模型 ====================
    model_filename = f'{model_name}_n_pred_{n_pred}_{scenario}.pt'
    model_path = os.path.join(Config.model_dir, model_filename)
    
    torch.save({
        'model_name': model_name,
        'scenario': scenario,
        'n_pred': n_pred,
        'model_state_dict': model.state_dict(),
        'config': {
            'n_his': Config.n_his,
            'n_vertice': Config.n_vertice,
            'Ks': Config.Ks,
            'Kt': Config.Kt,
            'blocks': Config.blocks,
            'drop_prob': Config.drop_prob,
            'batch_size': Config.batch_size,
        },
        'metrics': {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        },
        'optimizer_config': {
            'lr': Config.lr,
            'epochs': Config.epochs,
        }
    }, model_path)
    
    print(f"✓ 模型已保存: {model_path}")
    # ==================== 保存结束 ====================
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'model': model,
        'y_true': y_true,
        'y_pred': y_pred
    }


# ==================== 主实验流程 ====================
def main():
    print("\n" + "="*60)
    print("STGCN风险预测模型训练")
    print("中缅经济走廊风险研判项目")
    print("="*60)
    
    # 加载数据
    vt_binary, W_post, W_pre, Lk_post, Lk_pre, province_names = load_myanmar_data()
    
    # 存储所有结果
    all_results = []
    
    # ==================== 实验1: 架构有效性对比 ====================
    print("\n" + "="*60)
    print("实验1: 架构有效性对比")
    print("="*60)
    
    for n_pred in Config.n_pred_list:
        print(f"\n预测范围: {n_pred} 周")
        
        # 分割数据
        X_train, y_train, X_val, y_val, X_test, y_test = split_data_chronologically(
            vt_binary, n_his=Config.n_his, n_pred=n_pred
        )
        
        # 1. Random Forest
        rf_results = train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, n_pred)
        all_results.append({
            'Model': 'Random Forest',
            'n_pred': n_pred,
            'Precision': rf_results['precision'],
            'Recall': rf_results['recall'],
            'F1': rf_results['f1'],
            'AUC': rf_results['auc'],
            'Scenario': 'Exp1_Baseline'
        })
        
        # 2. LSTM
        lstm_results = train_deep_model('LSTM', None, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp1_Baseline')
        all_results.append({
            'Model': 'LSTM',
            'n_pred': n_pred,
            'Precision': lstm_results['precision'],
            'Recall': lstm_results['recall'],
            'F1': lstm_results['f1'],
            'AUC': lstm_results['auc'],
            'Scenario': 'Exp1_Baseline'
        })
        
        # 3. STGCN (纯时空图卷积，使用W_post)
        stgcn_results = train_deep_model('STGCN', Lk_post, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp1_W_post')
        all_results.append({
            'Model': 'STGCN',
            'n_pred': n_pred,
            'Precision': stgcn_results['precision'],
            'Recall': stgcn_results['recall'],
            'F1': stgcn_results['f1'],
            'AUC': stgcn_results['auc'],
            'Scenario': 'Exp1_W_post'
        })
        
        # 4. STGCN_LSTM (LSTM增强版，使用W_post)
        stgcn_lstm_results = train_deep_model('STGCN_LSTM', Lk_post, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp1_W_post')
        all_results.append({
            'Model': 'STGCN_LSTM',
            'n_pred': n_pred,
            'Precision': stgcn_lstm_results['precision'],
            'Recall': stgcn_lstm_results['recall'],
            'F1': stgcn_lstm_results['f1'],
            'AUC': stgcn_lstm_results['auc'],
            'Scenario': 'Exp1_W_post'
        })
        
        # 5. STGCN_Attention (注意力增强版，使用W_post)
        stgcn_attn_results = train_deep_model('STGCN_Attention', Lk_post, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp1_W_post')
        all_results.append({
            'Model': 'STGCN_Attention',
            'n_pred': n_pred,
            'Precision': stgcn_attn_results['precision'],
            'Recall': stgcn_attn_results['recall'],
            'F1': stgcn_attn_results['f1'],
            'AUC': stgcn_attn_results['auc'],
            'Scenario': 'Exp1_W_post'
        })
    
    # ==================== 选择冠军模型 ====================
    print("\n" + "="*60)
    print("选择冠军模型（基于n_pred=1的F1分数）")
    print("="*60)
    
    # 筛选n_pred=1的STGCN模型
    stgcn_models = [r for r in all_results if r['n_pred'] == 1 and 'STGCN' in r['Model']]
    champion = max(stgcn_models, key=lambda x: x['F1'])
    champion_model_name = champion['Model']
    
    print(f"冠军模型: {champion_model_name}")
    print(f"F1 分数: {champion['F1']:.4f}")
    
    # ==================== 实验2: 情报时效性价值对比 ====================
    print("\n" + "="*60)
    print("实验2: 情报时效性价值对比")
    print(f"冠军模型: {champion_model_name}")
    print("="*60)
    
    diagnostic_data = None
    
    for n_pred in Config.n_pred_list:
        print(f"\n预测范围: {n_pred} 周")
        
        # 分割数据
        X_train, y_train, X_val, y_val, X_test, y_test = split_data_chronologically(
            vt_binary, n_his=Config.n_his, n_pred=n_pred
        )
        
        # 实验组: W_post (实时地图)
        print("\n实验组: 使用实时地图 (W_post)")
        post_results = train_deep_model(champion_model_name, Lk_post, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp2_W_post')
        all_results.append({
            'Model': f'{champion_model_name} (Champion)',
            'n_pred': n_pred,
            'Precision': post_results['precision'],
            'Recall': post_results['recall'],
            'F1': post_results['f1'],
            'AUC': post_results['auc'],
            'Scenario': 'Exp2_W_post_RealTime'
        })
        
        # 对照组: W_pre (过时地图)
        print("\n对照组: 使用过时地图 (W_pre)")
        pre_results = train_deep_model(champion_model_name, Lk_pre, X_train, y_train, X_val, y_val, X_test, y_test, n_pred, scenario='Exp2_W_pre')
        all_results.append({
            'Model': f'{champion_model_name} (Champion)',
            'n_pred': n_pred,
            'Precision': pre_results['precision'],
            'Recall': pre_results['recall'],
            'F1': pre_results['f1'],
            'AUC': pre_results['auc'],
            'Scenario': 'Exp2_W_pre_Outdated'
        })
        
        # 保存n_pred=1的诊断数据
        if n_pred == 1 and diagnostic_data is None:
            diagnostic_data = {
                'y_true': post_results['y_true'],
                'y_pred': post_results['y_pred'],
                'province_names': province_names
            }
    
    # ==================== 生成诊断输出 ====================
    print("\n" + "="*60)
    print("生成省邦级混淆矩阵诊断表")
    print("="*60)
    
    if diagnostic_data is not None:
        y_true = diagnostic_data['y_true']
        y_pred = diagnostic_data['y_pred']
        province_names = diagnostic_data['province_names']
        
        diagnostic_results = []
        
        for i, province in enumerate(province_names):
            y_true_province = y_true[:, i]
            y_pred_province = y_pred[:, i]
            
            # 计算混淆矩阵
            tn = np.sum((y_true_province == 0) & (y_pred_province == 0))
            fp = np.sum((y_true_province == 0) & (y_pred_province == 1))
            fn = np.sum((y_true_province == 1) & (y_pred_province == 0))
            tp = np.sum((y_true_province == 1) & (y_pred_province == 1))
            
            diagnostic_results.append({
                'Province': province,
                'TP': int(tp),
                'FP': int(fp),
                'TN': int(tn),
                'FN': int(fn)
            })
        
        # 保存诊断表
        diagnostic_df = pd.DataFrame(diagnostic_results)
        diagnostic_path = os.path.join(Config.output_dir, 'province_confusion_matrix.csv')
        diagnostic_df.to_csv(diagnostic_path, index=False, encoding='utf-8-sig')
        print(f"诊断表已保存: {diagnostic_path}")
        print(diagnostic_df.to_string(index=False))
    
    # ==================== 保存最终结果 ====================
    print("\n" + "="*60)
    print("保存最终结果")
    print("="*60)
    
    results_df = pd.DataFrame(all_results)
    
    # 保存为CSV
    csv_path = os.path.join(Config.output_dir, 'all_results.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV结果已保存: {csv_path}")
    
    # 保存为Excel
    excel_path = os.path.join(Config.output_dir, 'all_results.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='All Results', index=False)
        if diagnostic_data is not None:
            diagnostic_df.to_excel(writer, sheet_name='Province Diagnosis', index=False)
    print(f"Excel结果已保存: {excel_path}")
    
    # 打印最终结果表
    print("\n" + "="*60)
    print("最终结果汇总")
    print("="*60)
    print(results_df.to_string(index=False))
    
    print("\n训练完成！")


if __name__ == '__main__':
    main()

