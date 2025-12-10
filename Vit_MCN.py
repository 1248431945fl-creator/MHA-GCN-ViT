import os

os.environ['WANDB_DISABLED'] = 'true'
os.environ['HF_HUB_OFFLINE'] = '1'  # 强制离线模式

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import KFold
from sklearn import metrics
import random
import timm
from skimage.transform import resize
import matplotlib.pyplot as plt
from tqdm import tqdm
import copy
import logging
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")


def setup_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    logger.info(f"Set random seed to {seed}")


# ViT语音编码器 - 离线版本
class AudioViTEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        try:
            # 使用离线模式加载ViT模型
            self.vit = timm.create_model(
                "vit_small_patch16_224",
                pretrained=False,  # 不使用在线预训练权重
                num_classes=0,
                global_pool=''  # 返回所有token
            )
            logger.info("Using randomly initialized ViT model (offline mode)")
        except Exception as e:
            logger.error(f"Error initializing ViT model: {e}")
            raise

        # 特征提取模块
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(640)  # 确保输出长度为640
        )

    def preprocess_spectrograms(self, spectrograms):
        """将64x640频谱图处理为ViT所需格式"""
        processed = []
        for spec in spectrograms:
            if spec.ndim == 3 and spec.shape[0] == 1:
                spec = spec.squeeze(0)

            # 保持宽高比缩放
            target_height = 64
            scale_factor = target_height / spec.shape[0]
            target_width = int(spec.shape[1] * scale_factor)

            resized = resize(spec, (target_height, target_width),
                             preserve_range=True, anti_aliasing=True)

            # 创建三通道图像 (3, 224, 224)
            final_image = np.zeros((3, 224, 224), dtype=np.float32)

            # 低频增强
            low_freq = resized[:target_height // 3, :]
            low_freq = resize(low_freq, (224, 224), preserve_range=True, anti_aliasing=True)

            # 高频增强
            high_freq = resized[2 * target_height // 3:, :]
            high_freq = resize(high_freq, (224, 224), preserve_range=True, anti_aliasing=True)

            # 原始频谱缩放
            orig = resize(resized, (224, 224), preserve_range=True, anti_aliasing=True)

            # 填充到三通道
            final_image[0] = orig
            final_image[1] = low_freq
            final_image[2] = high_freq

            # 归一化处理
            for c in range(3):
                channel = final_image[c]
                min_val = np.min(channel)
                max_val = np.max(channel)
                if max_val > min_val:
                    final_image[c] = (channel - min_val) / (max_val - min_val)

            processed.append(final_image)

        return np.array(processed)

    def forward(self, a):
        """
        输入: a - 音频时频谱图 [B, 64, 640]
        输出: [B, 64, 640]
        """
        # 1. 预处理: 转换为ViT输入格式
        a_np = a.cpu().numpy()
        processed = self.preprocess_spectrograms(a_np)  # [B, 3, 224, 224]
        x = torch.tensor(processed, dtype=torch.float32).to(a.device)

        # 2. 通过ViT模型 - 返回所有token [B, 197, 384]
        features = self.vit(x)

        # 3. 提取并处理特征
        # 去掉cls token，只保留patch tokens [B, 196, 384]
        patch_tokens = features[:, 1:, :]

        # 重塑为1D序列 (将空间维度视为时间序列)
        # [B, 196, 384] -> [B, 384, 196] (通道在前)
        patch_tokens = patch_tokens.permute(0, 2, 1)

        # 4. 通过特征提取模块 [B, 384, 196] -> [B, 64, 640]
        output = self.feature_extractor(patch_tokens)

        return output


# 脑网络编码器
class BrainEncoder(nn.Module):
    def __init__(self, input_dim=90, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, hidden_dim)

    def forward(self, x):
        # 添加通道维度 [B, 90, 90] -> [B, 1, 90, 90]
        x = x.unsqueeze(1)
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)


# 跨模态融合模型
class FusionModel(nn.Module):
    def __init__(self, brain_hidden=128, audio_hidden=64, num_classes=2):
        super().__init__()
        # 脑模态编码器
        self.brain_encoder = BrainEncoder(hidden_dim=brain_hidden)

        # 语音模态编码器
        self.audio_encoder = AudioViTEncoder()

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(brain_hidden + audio_hidden, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    def forward(self, brain, audio):
        # 编码脑数据
        brain_features = self.brain_encoder(brain)

        # 编码音频数据
        audio_features = self.audio_encoder(audio)

        # 全局平均池化音频特征 [B, 64, 640] -> [B, 64]
        audio_pooled = torch.mean(audio_features, dim=2)

        # 融合特征
        fused = torch.cat([brain_features, audio_pooled], dim=1)

        # 分类
        logits = self.fusion(fused)

        return logits


# 自定义数据集类
class MultimodalDataset(Dataset):
    def __init__(self, brain, audio, labels):
        self.brain = brain
        self.audio = audio
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.brain[idx],
            self.audio[idx],
            self.labels[idx]
        )


# 训练和评估函数
def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for brain, audio, labels in pbar:
        brain = brain.to(device).float()
        audio = audio.to(device).float()
        labels = labels.to(device).long()

        optimizer.zero_grad()

        # 前向传播
        outputs = model(brain, audio)
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计指标
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # 更新进度条
        pbar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_preds = []

    pbar = tqdm(test_loader, desc="Evaluating", leave=False)
    with torch.no_grad():
        for brain, audio, labels in pbar:
            brain = brain.to(device).float()
            audio = audio.to(device).float()
            labels = labels.to(device).long()

            # 前向传播
            outputs = model(brain, audio)
            loss = criterion(outputs, labels)

            # 统计指标
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    # 计算评估指标
    avg_loss = total_loss / len(test_loader)
    accuracy = metrics.accuracy_score(all_labels, all_preds)
    precision = metrics.precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = metrics.recall_score(all_labels, all_preds, average='weighted')
    f1 = metrics.f1_score(all_labels, all_preds, average='weighted')

    return avg_loss, accuracy, precision, recall, f1


# 主函数
def main():
    # 设置随机种子
    setup_seed(42)

    # 加载数据
    logger.info("Loading data...")
    try:
        # 请替换为实际路径
        path_brain = '/home/idal-01/code/IBGNN-master/datasets/HIV.mat'
        f_brain = loadmat(path_brain)
        brain_data_, Y_, filenames_brain = f_brain['dti'], f_brain['label'], f_brain['files']
        train_label = Y_.squeeze()

        # 加载音频特征
        audio_feature = np.load('data/txt/audio_features.npy')

        # 加载脑特征
        train_data_ = np.load('data/pcc.npy')

        # 排序数据
        sorted_indices = np.argsort(filenames_brain)
        train_label = train_label[sorted_indices]
        brain_data = brain_data_[sorted_indices]
        train_data = train_data_[sorted_indices]

        # 转换为PyTorch张量
        brain_tensor = torch.tensor(train_data).float()
        audio_tensor = torch.tensor(audio_feature).float()
        label_tensor = torch.tensor(train_label).long()

        logger.info(f"Brain data shape: {brain_tensor.shape}")
        logger.info(f"Audio data shape: {audio_tensor.shape}")
        logger.info(f"Labels shape: {label_tensor.shape}")
        logger.info(f"Class distribution: {np.bincount(train_label)}")

    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

    # 创建数据集
    full_dataset = MultimodalDataset(brain_tensor, audio_tensor, label_tensor)

    # 5折交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(full_dataset)):
        logger.info(f"\n=== Fold {fold + 1}/5 ===")

        # 创建数据加载器
        train_subset = torch.utils.data.Subset(full_dataset, train_idx)
        test_subset = torch.utils.data.Subset(full_dataset, test_idx)

        train_loader = DataLoader(
            train_subset, batch_size=32, shuffle=True, num_workers=4
        )

        test_loader = DataLoader(
            test_subset, batch_size=32, shuffle=False, num_workers=4
        )

        # 初始化模型
        model = FusionModel().to(device)

        # 打印模型参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params}")
        logger.info(f"Trainable parameters: {trainable_params}")

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )

        # 训练模型
        best_f1 = 0.0
        best_model = None

        for epoch in range(1, 51):  # 训练50个epoch
            logger.info(f"\nEpoch {epoch}/50")

            # 训练
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)

            # 评估
            val_loss, val_acc, val_precision, val_recall, val_f1 = evaluate(model, test_loader, criterion, device)

            # 更新学习率
            scheduler.step(val_f1)

            # 保存最佳模型
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_model = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), f"best_model_fold{fold + 1}.pth")
                logger.info(f"Saved new best model with F1: {val_f1:.4f}")

            # 打印结果
            logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            logger.info(f"Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} | Val F1: {val_f1:.4f}")

            # 保存当前轮次结果
            fold_results.append({
                'fold': fold + 1,
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_precision': val_precision,
                'val_recall': val_recall,
                'val_f1': val_f1
            })

        # 加载最佳模型进行最终评估
        model.load_state_dict(best_model)
        final_loss, final_acc, final_precision, final_recall, final_f1 = evaluate(model, test_loader, criterion, device)

        logger.info(f"\n=== Fold {fold + 1} Final Results ===")
        logger.info(
            f"Accuracy: {final_acc:.4f} | Precision: {final_precision:.4f} | Recall: {final_recall:.4f} | F1: {final_f1:.4f}")

        fold_results.append({
            'fold': fold + 1,
            'final_acc': final_acc,
            'final_precision': final_precision,
            'final_recall': final_recall,
            'final_f1': final_f1
        })

        # 保存中间结果
        np.save(f"fold_{fold + 1}_results.npy", fold_results)

    # 打印所有折叠结果
    logger.info("\n=== Final Results per Fold ===")
    final_metrics = []
    for res in fold_results:
        if 'final_acc' in res:
            logger.info(f"Fold {res['fold']}: "
                        f"Acc: {res['final_acc']:.4f}, "
                        f"Prec: {res['final_precision']:.4f}, "
                        f"Rec: {res['final_recall']:.4f}, "
                        f"F1: {res['final_f1']:.4f}")
            final_metrics.append(res)

    # 计算平均结果
    if final_metrics:
        avg_accuracy = np.mean([res['final_acc'] for res in final_metrics])
        avg_precision = np.mean([res['final_precision'] for res in final_metrics])
        avg_recall = np.mean([res['final_recall'] for res in final_metrics])
        avg_f1 = np.mean([res['final_f1'] for res in final_metrics])

        logger.info("\n=== Average Results ===")
        logger.info(f"Accuracy: {avg_accuracy:.4f} ± {np.std([res['final_acc'] for res in final_metrics]):.4f}")
        logger.info(f"Precision: {avg_precision:.4f} ± {np.std([res['final_precision'] for res in final_metrics]):.4f}")
        logger.info(f"Recall: {avg_recall:.4f} ± {np.std([res['final_recall'] for res in final_metrics]):.4f}")
        logger.info(f"F1 Score: {avg_f1:.4f} ± {np.std([res['final_f1'] for res in final_metrics]):.4f}")
    else:
        logger.warning("No final metrics found")

    # 保存最终结果
    np.save("final_results.npy", fold_results)
    logger.info("Results saved to final_results.npy")


if __name__ == "__main__":
    main()