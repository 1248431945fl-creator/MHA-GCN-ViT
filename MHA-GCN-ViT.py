import os
os.environ['WANDB_DISABLED'] = 'true'
os.environ['HF_HUB_OFFLINE'] = '1'

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.io import loadmat
from scipy.signal import stft
import pywt
from sklearn.model_selection import KFold, train_test_split
from sklearn import metrics
import random
import timm
from skimage.transform import resize
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, Subset
import logging
import copy
from tqdm import tqdm

# ----------------------------- 配置日志 -----------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

def setup_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    logger.info(f"Set random seed to {seed}")

# ============================= 数据预处理模块 =============================
class EEGPreprocessor:
    """EEG信号预处理：DWT特征 + PCC邻接矩阵 + STFT时频图（对齐论文）"""
    def __init__(self, fs=250, n_channel=29, wavelet='db4', level=3,
                 dwt_feature_len=15, dwt_time_len=180, stft_window='hann', stft_nperseg=128):
        self.fs = fs
        self.n_channel = n_channel
        self.wavelet = wavelet
        self.level = level
        self.dwt_feature_len = dwt_feature_len      # 15
        self.dwt_time_len = dwt_time_len            # 180
        self.stft_window = stft_window
        self.stft_nperseg = stft_nperseg

    def extract_dwt_features(self, eeg_signals):
        """
        输入: (N, C, T) 原始EEG信号
        输出: (N, C, 2700) 固定维度，对应论文 15×180 = 2700
        """
        N, C, T = eeg_signals.shape
        out = np.zeros((N, C, self.dwt_feature_len * self.dwt_time_len), dtype=np.float32)

        for n in range(N):
            for c in range(C):
                signal = eeg_signals[n, c, :]
                coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
                # coeffs: [cA_n, cD_n, cD_{n-1}, ..., cD1]
                processed = []
                for coeff in coeffs:
                    # 插值至固定长度 self.dwt_time_len
                    coeff_resized = np.interp(
                        np.linspace(0, len(coeff)-1, self.dwt_time_len),
                        np.arange(len(coeff)),
                        coeff
                    )
                    processed.append(coeff_resized)
                # 若特征数不足15，用零填充；若超出则截断
                if len(processed) < self.dwt_feature_len:
                    pad = [np.zeros(self.dwt_time_len) for _ in range(self.dwt_feature_len - len(processed))]
                    processed.extend(pad)
                else:
                    processed = processed[:self.dwt_feature_len]
                # 堆叠并展平: (15, 180) -> (2700,)
                feat = np.stack(processed, axis=0).reshape(-1)
                out[n, c, :] = feat[:self.dwt_feature_len * self.dwt_time_len]
        return out  # (N, C, 2700)

    def compute_pcc_adjacency(self, eeg_signals, threshold=0.3):
        """计算皮尔逊相关系数，阈值化得邻接矩阵 (N, C, C)"""
        adj_list = []
        for sample in eeg_signals:
            corr = np.corrcoef(sample)
            corr = np.nan_to_num(corr)
            adj = (np.abs(corr) > threshold).astype(np.float32)
            np.fill_diagonal(adj, 0)
            adj_list.append(adj)
        return np.array(adj_list)

    def extract_stft_spectrogram(self, eeg_signals):
        """
        简化实现：将所有通道STFT平均，生成三通道224x224时频图
        论文未明确多通道堆叠方式，此实现作为合理简化
        """
        spec_images = []
        for sample in eeg_signals:
            spec_avg = None
            for ch in range(self.n_channel):
                f, t, Zxx = stft(sample[ch], fs=self.fs, window=self.stft_window,
                                 nperseg=self.stft_nperseg, noverlap=self.stft_nperseg//2)
                mag = np.abs(Zxx)
                if spec_avg is None:
                    spec_avg = mag
                else:
                    spec_avg += mag
            spec_avg /= self.n_channel
            img = self._spectrogram_to_image(spec_avg)
            spec_images.append(img)
        return np.array(spec_images)

    def _spectrogram_to_image(self, spec):
        """频谱图 -> 三通道224x224（低频/高频增强）"""
        target_height = 64
        scale_factor = target_height / spec.shape[0]
        target_width = int(spec.shape[1] * scale_factor)
        resized = resize(spec, (target_height, target_width),
                         preserve_range=True, anti_aliasing=True)
        final_image = np.zeros((3, 224, 224), dtype=np.float32)
        low_freq = resized[:target_height//3, :]
        low_freq = resize(low_freq, (224, 224), preserve_range=True, anti_aliasing=True)
        high_freq = resized[2*target_height//3:, :]
        high_freq = resize(high_freq, (224, 224), preserve_range=True, anti_aliasing=True)
        orig = resize(resized, (224, 224), preserve_range=True, anti_aliasing=True)
        final_image[0] = orig
        final_image[1] = low_freq
        final_image[2] = high_freq
        for c in range(3):
            channel = final_image[c]
            min_val, max_val = np.min(channel), np.max(channel)
            if max_val > min_val:
                final_image[c] = (channel - min_val) / (max_val - min_val)
        return final_image

class AudioPreprocessor:
    """语音信号预处理：梅尔频谱图 -> ViT输入（假设已提供梅尔谱）"""
    def __init__(self, sr=16000, n_mels=64, n_fft=512, hop_length=160, target_length=640):
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_length = target_length

    def extract_mel_spectrogram(self, audio_signals):
        """若需从原始语音计算，可使用librosa；当前直接返回已处理特征"""
        return audio_signals

    def to_vit_image(self, mel_specs):
        """梅尔谱 -> 三通道224x224图像"""
        processed = []
        for spec in mel_specs:
            if spec.ndim == 3 and spec.shape[0] == 1:
                spec = spec.squeeze(0)
            target_height = 64
            scale_factor = target_height / spec.shape[0]
            target_width = int(spec.shape[1] * scale_factor)
            resized = resize(spec, (target_height, target_width),
                             preserve_range=True, anti_aliasing=True)
            final_image = np.zeros((3, 224, 224), dtype=np.float32)
            low_freq = resized[:target_height//3, :]
            low_freq = resize(low_freq, (224, 224), preserve_range=True, anti_aliasing=True)
            high_freq = resized[2*target_height//3:, :]
            high_freq = resize(high_freq, (224, 224), preserve_range=True, anti_aliasing=True)
            orig = resize(resized, (224, 224), preserve_range=True, anti_aliasing=True)
            final_image[0] = orig
            final_image[1] = low_freq
            final_image[2] = high_freq
            for c in range(3):
                channel = final_image[c]
                min_val, max_val = np.min(channel), np.max(channel)
                if max_val > min_val:
                    final_image[c] = (channel - min_val) / (max_val - min_val)
            processed.append(final_image)
        return np.array(processed)

# ============================= 模型定义（完全对齐论文） =============================

# ---------- 1. 基于邻域的多头图注意力（论文公式3.6-3.9）----------
class GraphMultiHeadAttention(nn.Module):
    """多头图注意力层：仅在邻接矩阵定义的邻域内计算注意力"""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        self.q_lin = nn.Linear(hidden_dim, hidden_dim)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        """
        x: (B, N, D)
        adj: (B, N, N) 邻接矩阵（二值或带权）
        return: (B, N, D)
        """
        B, N, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        # 线性变换并拆分为多头
        q = self.q_lin(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)
        k = self.k_lin(x).view(B, N, H, Dh).transpose(1, 2)
        v = self.v_lin(x).view(B, N, H, Dh).transpose(1, 2)

        # 计算缩放点积注意力
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # (B, H, N, N)

        # 掩蔽非邻域节点：将邻接矩阵扩展到多头维度，并将无连接的注意力分数设为 -inf
        adj_expanded = adj.unsqueeze(1).expand(-1, H, -1, -1)  # (B, H, N, N)
        # 确保自环（邻接矩阵对角线为0，但注意力应允许自注意力？论文邻域包括自身吗？邻接矩阵对角线为0，但图卷积加自环，此处应允许自注意力）
        # 为简单起见，我们使用邻接矩阵 + 单位阵作为掩码
        mask = (adj_expanded + torch.eye(N, device=adj.device).unsqueeze(0).unsqueeze(0)) > 0
        attn_scores = attn_scores.masked_fill(~mask, float('-inf'))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # 加权聚合
        out = torch.matmul(attn_probs, v)  # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_lin(out)
        return out

class GraphConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.gc = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, adj, h):
        # 对称归一化邻接矩阵（加自环）
        adj = adj + torch.eye(adj.size(-1), device=adj.device)
        d = adj.sum(dim=-1)
        d_inv_sqrt = torch.pow(d, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)
        adj_norm = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt

        h = self.gc(h)
        h = adj_norm @ h
        h = F.relu(h)
        h = self.dropout(h)
        return h

class MHA_GCN(nn.Module):
    """多头注意力增强图卷积网络（完全对齐论文）"""
    def __init__(self, node_feat_dim, hidden_dim=128, num_heads=4, num_classes=2, dropout=0.2):
        super().__init__()
        self.gcn1 = GraphConvLayer(node_feat_dim, hidden_dim, dropout)
        self.gcn2 = GraphConvLayer(hidden_dim, hidden_dim, dropout)
        self.graph_mha = GraphMultiHeadAttention(hidden_dim, num_heads, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, num_classes)
        )

    def forward(self, node_features, adj):
        h = self.gcn1(adj, node_features)
        h = self.gcn2(adj, h)
        h = self.graph_mha(h, adj)      # 多头图注意力（邻域内）
        h_pool = h.mean(dim=1)          # 全局平均池化（节点维度）
        logits = self.classifier(h_pool)
        return logits

# ---------- 2. EEG-ViT（EEG时频图建模）----------
class EEG_ViT(nn.Module):
    """基于ViT-base的EEG时频图特征提取（论文表2）"""
    def __init__(self, pretrained=False, num_classes=2):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=pretrained,
                                     num_classes=0, global_pool='')
        self.classifier = nn.Linear(768, num_classes)   # base输出768

    def forward(self, x):
        features = self.vit(x)          # (B, 197, 768)
        cls_token = features[:, 0, :]   # (B, 768)
        logits = self.classifier(cls_token)
        return logits

# ---------- 3. Audio-ViT（语音梅尔谱建模）----------
class Audio_ViT(nn.Module):
    """基于ViT-base的语音梅尔谱特征提取（论文表2）"""
    def __init__(self, pretrained=False, num_classes=2):
        super().__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=pretrained,
                                     num_classes=0, global_pool='')
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        features = self.vit(x)
        cls_token = features[:, 0, :]
        logits = self.classifier(cls_token)
        return logits

# ---------- 4. 决策级加权融合 ----------
class DecisionFusion:
    """根据验证集准确率加权融合"""
    def __init__(self, weights=None):
        self.weights = weights

    def fit_weights(self, val_accs):
        self.weights = np.array(val_accs) / np.sum(val_accs)
        logger.info(f"Decision fusion weights: {self.weights}")

    def predict(self, logits_list):
        probs_list = [F.softmax(logits, dim=1) for logits in logits_list]
        fused_probs = sum(w * prob for w, prob in zip(self.weights, probs_list))
        return fused_probs

# ============================= 训练与评估 =============================
def train_epoch_gcn(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0, 0, 0
    for node_feat, adj, labels in loader:
        node_feat, adj, labels = node_feat.to(device).float(), adj.to(device).float(), labels.to(device).long()
        optimizer.zero_grad()
        logits = model(node_feat, adj)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss/len(loader), correct/total

def evaluate_gcn(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for node_feat, adj, labels in loader:
            node_feat, adj, labels = node_feat.to(device).float(), adj.to(device).float(), labels.to(device).long()
            logits = model(node_feat, adj)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = metrics.accuracy_score(all_labels, all_preds)
    f1 = metrics.f1_score(all_labels, all_preds, average='weighted')
    return total_loss/len(loader), acc, f1

def train_epoch_vit(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0, 0, 0
    for img, labels in loader:
        img, labels = img.to(device).float(), labels.to(device).long()
        optimizer.zero_grad()
        logits = model(img)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss/len(loader), correct/total

def evaluate_vit(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for img, labels in loader:
            img, labels = img.to(device).float(), labels.to(device).long()
            logits = model(img)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = metrics.accuracy_score(all_labels, all_preds)
    f1 = metrics.f1_score(all_labels, all_preds, average='weighted')
    return total_loss/len(loader), acc, f1

# ============================= 主程序（5折交叉验证，完全对齐论文） =============================
def main():
    setup_seed(42)

    # ----- 1. 加载数据（与原始代码一致）-----
    fmri_flat = np.load('./fMri_pcc.npy')          # (1015, 90, 90)
    fmri_5 = fmri_flat.reshape(203, 5, 90, 90)    # (203,5,90,90)
    fmri_10 = np.repeat(fmri_5, repeats=2, axis=1) # (203,10,90,90)
    brain_raw = fmri_10.reshape(2030, 90, 90)     # (2030,90,90)

    audio_10 = np.load('stft_data_fixed_10/all_stfts_64x640.npy')  # (203,10,64,640)
    audio_features = audio_10.reshape(2030, 64, 640)              # (2030,64,640)

    path_brain = '/home/idal-01/code/IBGNN-master/datasets/HIV.mat'
    f_brain = loadmat(path_brain)
    labels_203 = f_brain['label'].squeeze()        # (203,)
    Y = np.repeat(labels_203, repeats=10)          # (2030,)

    # ----- 2. 特征提取 -----
    logger.info("Extracting EEG features...")
    eeg_pp = EEGPreprocessor(fs=250, n_channel=brain_raw.shape[1], wavelet='db4', level=3)
    dwt_features = eeg_pp.extract_dwt_features(brain_raw)      # (2030, 29, 2700)
    pcc_adj = eeg_pp.compute_pcc_adjacency(brain_raw, threshold=0.3)  # (2030, 29, 29)
    eeg_spec_images = eeg_pp.extract_stft_spectrogram(brain_raw)      # (2030, 3, 224, 224)

    logger.info("Processing audio features for ViT...")
    audio_pp = AudioPreprocessor()
    audio_spec_images = audio_pp.to_vit_image(audio_features)  # (2030, 3, 224, 224)

    # 转换为 Tensor
    dwt_tensor = torch.tensor(dwt_features).float()
    adj_tensor = torch.tensor(pcc_adj).float()
    eeg_img_tensor = torch.tensor(eeg_spec_images).float()
    audio_img_tensor = torch.tensor(audio_spec_images).float()
    label_tensor = torch.tensor(Y).long()

    logger.info(f"DWT node features: {dwt_tensor.shape}")
    logger.info(f"PCC adjacency: {adj_tensor.shape}")
    logger.info(f"EEG spectrogram images: {eeg_img_tensor.shape}")
    logger.info(f"Audio mel-spectrogram images: {audio_img_tensor.shape}")

    # 创建三个独立数据集
    dataset_gcn = TensorDataset(dwt_tensor, adj_tensor, label_tensor)
    dataset_eegvit = TensorDataset(eeg_img_tensor, label_tensor)
    dataset_audiovit = TensorDataset(audio_img_tensor, label_tensor)

    # ----- 3. 五折交叉验证（每折内再划分验证集）-----
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    all_fused_metrics = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(dataset_gcn)):
        logger.info(f"\n========== Fold {fold+1}/5 ==========")

        # 从训练集中再划分80%训练，20%验证
        train_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=42, shuffle=True)

        # ----- 构建各子模型的 DataLoader -----
        # 训练集
        train_sub_gcn = Subset(dataset_gcn, train_idx)
        train_sub_eegvit = Subset(dataset_eegvit, train_idx)
        train_sub_audiovit = Subset(dataset_audiovit, train_idx)

        # 验证集（用于早停和权重计算）
        val_sub_gcn = Subset(dataset_gcn, val_idx)
        val_sub_eegvit = Subset(dataset_eegvit, val_idx)
        val_sub_audiovit = Subset(dataset_audiovit, val_idx)

        # 测试集
        test_sub_gcn = Subset(dataset_gcn, test_idx)
        test_sub_eegvit = Subset(dataset_eegvit, test_idx)
        test_sub_audiovit = Subset(dataset_audiovit, test_idx)

        # DataLoader（论文batch_size=4）
        batch_size = 4
        train_loader_gcn = DataLoader(train_sub_gcn, batch_size=batch_size, shuffle=True)
        val_loader_gcn   = DataLoader(val_sub_gcn,   batch_size=batch_size, shuffle=False)
        test_loader_gcn  = DataLoader(test_sub_gcn,  batch_size=batch_size, shuffle=False)

        train_loader_eegvit = DataLoader(train_sub_eegvit, batch_size=batch_size, shuffle=True)
        val_loader_eegvit   = DataLoader(val_sub_eegvit,   batch_size=batch_size, shuffle=False)
        test_loader_eegvit  = DataLoader(test_sub_eegvit,  batch_size=batch_size, shuffle=False)

        train_loader_audiovit = DataLoader(train_sub_audiovit, batch_size=batch_size, shuffle=True)
        val_loader_audiovit   = DataLoader(val_sub_audiovit,   batch_size=batch_size, shuffle=False)
        test_loader_audiovit  = DataLoader(test_sub_audiovit,  batch_size=batch_size, shuffle=False)

        # ----- 初始化模型（论文vit_base）-----
        gcn_model = MHA_GCN(node_feat_dim=dwt_tensor.shape[-1],
                            hidden_dim=128, num_heads=4, num_classes=2).to(device)
        eegvit_model = EEG_ViT(pretrained=False, num_classes=2).to(device)
        audiovit_model = Audio_ViT(pretrained=False, num_classes=2).to(device)

        # ----- 优化器（论文lr=0.001）-----
        optim_gcn = optim.Adam(gcn_model.parameters(), lr=0.001, weight_decay=1e-4)
        optim_eegvit = optim.Adam(eegvit_model.parameters(), lr=0.001, weight_decay=1e-4)
        optim_audiovit = optim.Adam(audiovit_model.parameters(), lr=0.001, weight_decay=1e-4)

        scheduler_gcn = optim.lr_scheduler.ReduceLROnPlateau(optim_gcn, mode='max', factor=0.5, patience=5)
        scheduler_eegvit = optim.lr_scheduler.ReduceLROnPlateau(optim_eegvit, mode='max', factor=0.5, patience=5)
        scheduler_audiovit = optim.lr_scheduler.ReduceLROnPlateau(optim_audiovit, mode='max', factor=0.5, patience=5)

        # ----- 训练 MHA-GCN（论文epoch=400）-----
        logger.info("Training MHA-GCN ...")
        best_val_f1_gcn = 0.0
        best_gcn_state = None
        for epoch in range(1, 401):
            train_loss, train_acc = train_epoch_gcn(gcn_model, train_loader_gcn, optim_gcn, device)
            val_loss, val_acc, val_f1 = evaluate_gcn(gcn_model, val_loader_gcn, device)
            scheduler_gcn.step(val_f1)
            if val_f1 > best_val_f1_gcn:
                best_val_f1_gcn = val_f1
                best_gcn_state = copy.deepcopy(gcn_model.state_dict())
            if epoch % 50 == 0:
                logger.info(f"  Epoch {epoch:3d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        gcn_model.load_state_dict(best_gcn_state)
        _, val_acc_gcn, val_f1_gcn = evaluate_gcn(gcn_model, val_loader_gcn, device)
        logger.info(f"  MHA-GCN best Val Acc: {val_acc_gcn:.4f}, F1: {val_f1_gcn:.4f}")

        # ----- 训练 EEG-ViT -----
        logger.info("Training EEG-ViT ...")
        best_val_f1_eegvit = 0.0
        best_eegvit_state = None
        for epoch in range(1, 401):
            train_loss, train_acc = train_epoch_vit(eegvit_model, train_loader_eegvit, optim_eegvit, device)
            val_loss, val_acc, val_f1 = evaluate_vit(eegvit_model, val_loader_eegvit, device)
            scheduler_eegvit.step(val_f1)
            if val_f1 > best_val_f1_eegvit:
                best_val_f1_eegvit = val_f1
                best_eegvit_state = copy.deepcopy(eegvit_model.state_dict())
            if epoch % 50 == 0:
                logger.info(f"  Epoch {epoch:3d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        eegvit_model.load_state_dict(best_eegvit_state)
        _, val_acc_eegvit, val_f1_eegvit = evaluate_vit(eegvit_model, val_loader_eegvit, device)
        logger.info(f"  EEG-ViT best Val Acc: {val_acc_eegvit:.4f}, F1: {val_f1_eegvit:.4f}")

        # ----- 训练 Audio-ViT -----
        logger.info("Training Audio-ViT ...")
        best_val_f1_audiovit = 0.0
        best_audiovit_state = None
        for epoch in range(1, 401):
            train_loss, train_acc = train_epoch_vit(audiovit_model, train_loader_audiovit, optim_audiovit, device)
            val_loss, val_acc, val_f1 = evaluate_vit(audiovit_model, val_loader_audiovit, device)
            scheduler_audiovit.step(val_f1)
            if val_f1 > best_val_f1_audiovit:
                best_val_f1_audiovit = val_f1
                best_audiovit_state = copy.deepcopy(audiovit_model.state_dict())
            if epoch % 50 == 0:
                logger.info(f"  Epoch {epoch:3d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        audiovit_model.load_state_dict(best_audiovit_state)
        _, val_acc_audiovit, val_f1_audiovit = evaluate_vit(audiovit_model, val_loader_audiovit, device)
        logger.info(f"  Audio-ViT best Val Acc: {val_acc_audiovit:.4f}, F1: {val_f1_audiovit:.4f}")

        # ----- 决策融合权重（基于验证集准确率，论文3.5节）-----
        fusion = DecisionFusion()
        fusion.fit_weights([val_acc_gcn, val_acc_eegvit, val_acc_audiovit])

        # ----- 在测试集上评估融合模型 -----
        gcn_model.eval()
        eegvit_model.eval()
        audiovit_model.eval()
        all_labels, all_fused_preds = [], []
        with torch.no_grad():
            for (node_feat, adj, labels), (eeg_img, _), (audio_img, _) in zip(
                    test_loader_gcn, test_loader_eegvit, test_loader_audiovit):
                node_feat, adj = node_feat.to(device).float(), adj.to(device).float()
                eeg_img = eeg_img.to(device).float()
                audio_img = audio_img.to(device).float()
                labels = labels.to(device).long()

                logits_gcn = gcn_model(node_feat, adj)
                logits_eegvit = eegvit_model(eeg_img)
                logits_audiovit = audiovit_model(audio_img)

                fused_probs = fusion.predict([logits_gcn, logits_eegvit, logits_audiovit])
                pred = fused_probs.argmax(dim=1)
                all_fused_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        fused_acc = metrics.accuracy_score(all_labels, all_fused_preds)
        fused_f1 = metrics.f1_score(all_labels, all_fused_preds, average='weighted')
        fused_precision = metrics.precision_score(all_labels, all_fused_preds, average='weighted', zero_division=0)
        fused_recall = metrics.recall_score(all_labels, all_fused_preds, average='weighted')

        logger.info(f"\n>>> Fold {fold+1} Decision Fusion Results (test set):")
        logger.info(f"    Accuracy: {fused_acc:.4f}, Precision: {fused_precision:.4f}, Recall: {fused_recall:.4f}, F1: {fused_f1:.4f}")

        all_fused_metrics.append({
            'fold': fold+1,
            'acc': fused_acc,
            'precision': fused_precision,
            'recall': fused_recall,
            'f1': fused_f1
        })

        # 保存最佳模型权重
        torch.save(best_gcn_state, f"best_gcn_fold{fold+1}.pth")
        torch.save(best_eegvit_state, f"best_eegvit_fold{fold+1}.pth")
        torch.save(best_audiovit_state, f"best_audiovit_fold{fold+1}.pth")

    # ----- 4. 最终平均结果 -----
    logger.info("\n========== Final Average Results (5-Fold CV) ==========")
    avg_acc = np.mean([m['acc'] for m in all_fused_metrics])
    std_acc = np.std([m['acc'] for m in all_fused_metrics])
    avg_prec = np.mean([m['precision'] for m in all_fused_metrics])
    avg_rec = np.mean([m['recall'] for m in all_fused_metrics])
    avg_f1 = np.mean([m['f1'] for m in all_fused_metrics])
    std_f1 = np.std([m['f1'] for m in all_fused_metrics])

    logger.info(f"Accuracy:  {avg_acc:.4f} ± {std_acc:.4f}")
    logger.info(f"Precision: {avg_prec:.4f}")
    logger.info(f"Recall:    {avg_rec:.4f}")
    logger.info(f"F1 Score:  {avg_f1:.4f} ± {std_f1:.4f}")

    np.save("final_fusion_results.npy", all_fused_metrics)
    logger.info("Results saved to final_fusion_results.npy")

if __name__ == "__main__":
    main()