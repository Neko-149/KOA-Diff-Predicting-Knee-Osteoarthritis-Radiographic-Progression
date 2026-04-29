import torch
import torch.nn as nn
from torchvision.models import resnet18

class MRIEmbedder(nn.Module):
    def __init__(self, context_dim, num_positions):
        super().__init__()
        # Use ResNet to extract global features
        resnet = resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Change input channel to single channel
        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-2],  # Remove the final fully connected and global pooling layers
            nn.AdaptiveAvgPool2d((1, 1))   # Global average pooling
        )
        self.fc = nn.Linear(resnet.fc.in_features, context_dim)  # 512 -> context_dim
        
        # Learnable position encoding
        self.position_encoding = nn.Parameter(torch.randn(num_positions, context_dim))

    def forward(self, x):
        """
        Input: x (b, n, 224, 224)
        Output: encoded_features (b, n, context_dim)
        """
        b, n, h, w = x.shape
        x = x.view(b * n, 1, h, w)  # Flatten batch and sequence dimensions into a single batch
        features = self.feature_extractor(x)  # (b*n, 512, 1, 1)
        features = features.view(b, n, -1)  # Reshape to (b, n, 512)
        encoded_features = self.fc(features)  # (b, n, context_dim)
        
        # Add learnable position encoding
        encoded_features += self.position_encoding.unsqueeze(0)  # (1, n, context_dim)
        return encoded_features


class MRI_Meta_Embedder_add(nn.Module):
    def __init__(self, context_dim, num_positions):
        super().__init__()
        # Use ResNet to extract global features
        resnet = resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Change input channel to single channel
        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-2],  # Remove the final fully connected and global pooling layers
            nn.AdaptiveAvgPool2d((1, 1))   # Global average pooling
        )
        self.fc = nn.Linear(resnet.fc.in_features, context_dim)  # 512 -> context_dim
        self.fc_meta = nn.Sequential(
            nn.Linear(4, context_dim),
            nn.ReLU(),
            nn.Linear(context_dim, context_dim),
        )
        # Compute gating weights
        self.fc_gate = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.Sigmoid()  # Output range is (0,1)
        )
        # Learnable position encoding
        self.position_encoding = nn.Parameter(torch.randn(num_positions, context_dim))

    def forward(self, x, meta):
        """
        Input: x (b, n, 224, 224)
        Output: encoded_features (b, n, context_dim)
        """
        MRI = x
        meta = meta.squeeze(1)
        b, n, h, w = MRI.shape
        MRI = MRI.view(b * n, 1, h, w)  # Flatten batch and sequence dimensions into a single batch
        features = self.feature_extractor(MRI)  # (b*n, 512, 1, 1)
        features = features.view(b, n, -1)  # Reshape to (b, n, 512)
        encoded_features = self.fc(features)  # (b, n, context_dim)
        
        # Drop MRI features (mask all)
        # encoded_features = torch.zeros_like(encoded_features)  # Set all positions in encoded_features to zero
        
        meta_features = self.fc_meta(meta)  # (b, 1, context_dim)

        gate = self.fc_gate(meta_features)  # (b, 1, context_dim)
        
        # Control the influence of metadata on image features
        encoded_features = encoded_features + gate * meta_features

        # Add position encoding
        encoded_features += self.position_encoding.unsqueeze(0)  # (1, n, context_dim)
        
        return encoded_features

class MRI_Meta_Embedder_add_simple(nn.Module):
    def __init__(self, context_dim, num_positions):
        super().__init__()
        # 使用 ResNet 提取全局特征
        resnet = resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # 修改输入通道为单通道
        self.feature_extractor = nn.Sequential(
            *list(resnet.children())[:-2],  # 去掉最后的全连接层和全局池化层
            nn.AdaptiveAvgPool2d((1, 1))   # 全局平均池化
        )
        self.fc = nn.Linear(resnet.fc.in_features, context_dim)  # 512->context_dim
        self.fc_meta = nn.Sequential(
            nn.Linear(4, context_dim),
            nn.ReLU(),
            nn.Linear(context_dim, context_dim),
        )
        # 计算门控权重
        self.fc_gate = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.Sigmoid()  # 输出范围在 (0,1)
        )
        # 可学习的位置编码
        self.position_encoding = nn.Parameter(torch.randn(num_positions, context_dim))

    def forward(self, x,meta):
        """
        输入: x (b, n, 224, 224)
        输出: encoded_features (b, n, context_dim)
        """
        MRI = x
        meta = meta.squeeze(1)
        b, n, h, w = MRI.shape
        MRI = MRI.view(b * n, 1, h, w)  # 展开 batch 和序列维度为单一 batch
        features = self.feature_extractor(MRI)  # (b*n, 512, 1, 1)
        features = features.view(b, n, -1)  # 恢复为 (b, n, 512)
        encoded_features = self.fc(features)  # (b, n, context_dim)
        
        #drop MRI features(mask all)
        #encoded_features = torch.zeros_like(encoded_features)  # 将 encoded_features 所有位置置 0
        
        meta_features = self.fc_meta(meta)  # (b, 1, context_dim)

        gate = self.fc_gate(meta_features)  # (b, 1, context_dim)
        
        # **控制元数据对图像特征的影响**
        encoded_features = encoded_features + gate * meta_features

        # 加入位置编码
        encoded_features += self.position_encoding.unsqueeze(0)  # (1, n, context_dim)
        
        return encoded_features