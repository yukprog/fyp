# FYP/code/siamese_network/modeling/model.py

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
import os
import torchvision.models as m
from itertools import chain

import pywt
import numpy as np
from skimage.feature import local_binary_pattern
import cv2

try:
    import torch_geometric.nn as gnn
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    print("Warning: PyTorch Geometric not found. GNN functionality will be disabled.")

class SiameseNetwork(nn.Module):
    """
    A Siamese Network with a sequential CNN backbone for embedding generation.

    This model uses a custom CNN architecture to process two or three input images
    (anchor, positive, negative) and outputs corresponding embedding vectors,
    which are L2-normalized. It is designed for use with triplet or contrastive loss.

    Methods:
        forward_one(x): Processes a single input tensor to produce an embedding.
        forward(input1, input2, input3=None): Processes a pair or triplet of inputs.
    """
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.cnn1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=10),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=7),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(128, 128, kernel_size=4),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=4),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
        )

    def forward_one(self, x):
        """
        Processes a single batch of images to generate their embeddings.

        Args:
            x (torch.Tensor): A batch of input images.

        Returns:
            torch.Tensor: The L2-normalized embedding vectors for the images.
        """
        output = self.cnn1(x)
        output = output.view(output.size()[0], -1)
        output = self.fc1(output)
        output = F.normalize(output, p=2, dim=1)
        return output

    def forward(self, input1, input2, input3=None):
        """
        Processes a pair or triplet of image batches.

        Args:
            input1 (torch.Tensor): The anchor image batch.
            input2 (torch.Tensor): The positive image batch.
            input3 (torch.Tensor, optional): The negative image batch. If provided,
                the model runs in triplet mode. Defaults to None.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] or tuple[torch.Tensor, torch.Tensor]:
            Embeddings for the inputs. Returns a triplet if input3 is provided, otherwise a pair.
        """
        output1 = self.forward_one(input1)
        output2 = self.forward_one(input2)
        
        if input3 is not None:
            output3 = self.forward_one(input3)
            return output1, output2, output3

        return output1, output2

class PretrainedSiameseCNN(nn.Module):
    """
    A Siamese Network using a pre-trained ResNet-18 as the backbone.

    The ResNet is adapted for single-channel (grayscale) input by modifying the
    first convolutional layer. The final classification layer is replaced with a
    custom fully connected head to produce embeddings.

    Args:
        embedding_dim (int): The dimensionality of the output embedding. Defaults to 4096.

    Methods:
        forward_one(x): Processes a single input tensor to produce an embedding.
        forward(input1, input2, input3=None): Processes a pair or triplet of inputs.
    """
    def __init__(self, embedding_dim=4096):
        super(PretrainedSiameseCNN, self).__init__()
        self.resnet = m.resnet18(weights=m.ResNet18_Weights.IMAGENET1K_V1)
        original_conv1_weights = self.resnet.conv1.weight.data
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet.conv1.weight.data = original_conv1_weights.mean(dim=1, keepdim=True)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, embedding_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward_one(self, x):
        """
        Processes a single batch of images to generate their embeddings.

        Args:
            x (torch.Tensor): A batch of input images.

        Returns:
            torch.Tensor: The L2-normalized embedding vectors for the images.
        """
        output = self.resnet(x)
        output = F.normalize(output, p=2, dim=1)
        return output

    def forward(self, input1, input2, input3=None):
        """
        Processes a pair or triplet of image batches.

        Args:
            input1 (torch.Tensor): The anchor image batch.
            input2 (torch.Tensor): The positive image batch.
            input3 (torch.Tensor, optional): The negative image batch. Defaults to None.

        Returns:
            tuple: Embeddings for the inputs.
        """
        output1 = self.forward_one(input1)
        output2 = self.forward_one(input2)
        
        if input3 is not None:
            output3 = self.forward_one(input3)
            return output1, output2, output3

        return output1, output2

class MultiScaleBlock(nn.Module):
    """
    A multi-scale convolutional block inspired by the Inception architecture.

    It applies multiple parallel convolutional branches with different kernel sizes
    and concatenates their outputs, followed by a linear projection and a residual connection.

    Args:
        in_channels (int): Number of input channels.
        c1, c2, c3, c4 (int or tuple): Configuration for the output channels of each branch.
    """
    def __init__(self, in_channels, c1, c2, c3, c4):
        super(MultiScaleBlock, self).__init__()
        self.branch1 = nn.Conv2d(in_channels, c1, kernel_size=1)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, c2[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c2[0], c2[1], kernel_size=(1, 3), padding=(0, 1)), nn.ReLU(inplace=True),
            nn.Conv2d(c2[1], c2[2], kernel_size=(3, 1), padding=(1, 0))
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c3[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c3[0], c3[1], kernel_size=(1, 5), padding=(0, 2)), nn.ReLU(inplace=True),
            nn.Conv2d(c3[1], c3[2], kernel_size=(5, 1), padding=(2, 0))
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, c4[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c4[0], c4[1], kernel_size=(1, 7), padding=(0, 3)), nn.ReLU(inplace=True),
            nn.Conv2d(c4[1], c4[2], kernel_size=(7, 1), padding=(3, 0))
        )
        self.conv_linear = nn.Conv2d(c1 + c2[2] + c3[2] + c4[2], in_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        shortcut = x
        out1, out2, out3, out4 = self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)
        x_concat = torch.cat([out1, out2, out3, out4], 1)
        out = self.conv_linear(x_concat)
        out = out + shortcut
        out = self.relu(out)
        return out

class ReductionBlock(nn.Module):
    """
    A block for reducing the spatial dimensions of feature maps.

    It uses parallel branches with different pooling and strided convolutions to
    capture features at multiple scales during downsampling.

    Args:
        in_channels (int): Number of input channels.
        c2, c3, c4 (tuple): Configuration for the output channels of convolutional branches.
    """
    def __init__(self, in_channels, c2, c3, c4):
        super(ReductionBlock, self).__init__()
        self.branch1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, c2[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c2[0], c2[1], kernel_size=3, stride=2, padding=1)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c3[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c3[0], c3[1], kernel_size=5, stride=2, padding=2)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, c4[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c4[0], c4[1], kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c4[1], c4[2], kernel_size=5, stride=2, padding=2)
        )
    def forward(self, x):
        out1, out2, out3, out4 = self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)
        return torch.cat([out1, out2, out3, out4], 1)

class MSB_Backbone(nn.Module):
    """
    The visual backbone composed of MultiScaleBlocks and ReductionBlocks.

    This network processes an image and extracts a fixed-size visual feature vector.
    """
    def __init__(self):
        super(MSB_Backbone, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.msb1 = MultiScaleBlock(in_channels=64, c1=32, c2=(32,32,64), c3=(32,32,64), c4=(32,32,64))
        self.rb1 = ReductionBlock(in_channels=64, c2=(32,64), c3=(32,64), c4=(32,32,64))
        self.msb2 = MultiScaleBlock(in_channels=256, c1=128, c2=(64,64,128), c3=(64,64,128), c4=(64,64,128))
        self.rb2 = ReductionBlock(in_channels=256, c2=(64,128), c3=(64,128), c4=(64,64,128))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.msb1(x)
        x = self.rb1(x)
        x = self.msb2(x)
        x = self.rb2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x

class GlobalFeatureExtractor(nn.Module):
    """
    A non-trainable module to extract handcrafted global features from an image.

    This module extracts features based on Wavelet transforms, Local Ternary Patterns,
    and Hu moments to capture texture and shape information that is complementary
    to learned deep features.

    Args:
        ltp_points (int): Number of points for LTP calculation.
        ltp_radius (int): Radius for LTP calculation.
        wavelet_levels (int): Number of decomposition levels for wavelet transform.
    """
    def __init__(self, ltp_points=8, ltp_radius=1, wavelet_levels=2):
        super().__init__()
        self.ltp_points = ltp_points
        self.ltp_radius = ltp_radius
        self.wavelet_levels = wavelet_levels
        self.ltp_dim = 2 * (self.ltp_points + 2)
        self.wavelet_dim = self.wavelet_levels * 3 * 2
        self.hu_dim = 7 
        self.output_dim = self.ltp_dim + self.wavelet_dim + self.hu_dim
        print(f"GlobalFeatureExtractor initialized. Output dim: {self.output_dim} (LTP: {self.ltp_dim}, Wavelet: {self.wavelet_dim}, Hu: {self.hu_dim})")

    def _extract_ltp(self, image_np):
        lbp = local_binary_pattern(image_np, P=self.ltp_points, R=self.ltp_radius, method='uniform')
        ltp_bins = self.ltp_points + 2
        ltp_hist, _ = np.histogram(lbp, density=True, bins=ltp_bins, range=(0, ltp_bins))
        return np.concatenate([ltp_hist, ltp_hist]).astype(np.float32)

    def _extract_wavelets(self, image_np):
        coeffs = pywt.wavedec2(image_np, 'haar', level=self.wavelet_levels)
        features = []
        for i in range(1, self.wavelet_levels + 1):
            for sub_band in coeffs[i]:
                features.append(np.mean(sub_band))
                features.append(np.std(sub_band))
        return np.array(features, dtype=np.float32)

    def _extract_hu_moments(self, image_np):
        image_uint8 = (image_np * 255).astype(np.uint8)
        moments = cv2.moments(image_uint8)
        hu_moments = cv2.HuMoments(moments)
        hu_moments_log = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-7)
        return hu_moments_log.flatten().astype(np.float32)

    def forward(self, x):
        batch_images_np = x.cpu().numpy()
        batch_features = []
        for i in range(batch_images_np.shape[0]):
            image_np = (batch_images_np[i, 0] * 0.5) + 0.5 
            wavelet_feats = self._extract_wavelets(image_np)
            ltp_feats = self._extract_ltp(image_np)
            hu_feats = self._extract_hu_moments(image_np)
            global_features = np.concatenate([wavelet_feats, ltp_feats, hu_feats])
            batch_features.append(global_features)
        return torch.tensor(np.array(batch_features), device=x.device, dtype=torch.float32)

class SiameseSimilarityNetwork(nn.Module):
    """
    The original Siamese Similarity Network (SSN) model.

    It uses the MSB_Backbone to generate embeddings for two input images.
    The Euclidean and Cosine distances between these embeddings are then fed into
    a small MLP (similarity_head) to produce a final similarity score between 0 and 1.
    """
    def __init__(self):
        super(SiameseSimilarityNetwork, self).__init__()
        self.backbone = MSB_Backbone()
        self.similarity_head = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(), nn.Dropout(0.45),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )
    def forward(self, input1, input2):
        emb1, emb2 = self.backbone(input1), self.backbone(input2)
        euc_dist = F.pairwise_distance(emb1, emb2, p=2, eps=1e-6)
        cos_dist = 1 - F.cosine_similarity(emb1, emb2, eps=1e-6)
        distances = torch.cat((euc_dist.unsqueeze(1), cos_dist.unsqueeze(1)), dim=1)
        similarity_score = self.similarity_head(distances)
        return similarity_score.squeeze(dim=1)

class HybridSSN(nn.Module):
    """
    A hybrid Siamese Similarity Network combining learned and handcrafted features.

    This model has two branches: a learned visual branch (MSB_Backbone) and a
    handcrafted global feature branch (GlobalFeatureExtractor). The features from
    both are concatenated and fused to create a hybrid embedding. This embedding
    is then used to compute a similarity score, similar to the original SSN.

    Args:
        pretrained_visual_path (str, optional): Path to a pretrained SSN model
            to initialize the weights of the visual backbone. Defaults to None.
    """
    def __init__(self, pretrained_visual_path=None):
        super(HybridSSN, self).__init__()
        self.visual_backbone = MSB_Backbone()
        visual_dim = 640
        if pretrained_visual_path and os.path.exists(pretrained_visual_path):
            print(f"Loading pretrained weights for visual backbone from: {pretrained_visual_path}")
            pretrained_dict = torch.load(pretrained_visual_path, map_location='cpu')
            visual_backbone_dict = self.visual_backbone.state_dict()
            renamed_pretrained_dict = {
                key.replace('backbone.', ''): value 
                for key, value in pretrained_dict.items() 
                if key.startswith('backbone.')
            }
            visual_backbone_dict.update(renamed_pretrained_dict)
            self.visual_backbone.load_state_dict(visual_backbone_dict)
            print("Successfully loaded pretrained weights into visual_backbone.")
        elif pretrained_visual_path:
            print(f"Warning: Pretrained path specified but not found: {pretrained_visual_path}")

        self.global_backbone = GlobalFeatureExtractor()
        global_dim = self.global_backbone.output_dim
        combined_dim = visual_dim + global_dim
        self.fusion_head = nn.Sequential(
            nn.BatchNorm1d(combined_dim),
            nn.Linear(combined_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 1024)
        )
        self.similarity_head = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(), nn.Dropout(0.45),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        print(f"HybridSSN initialized. Combined feature dim: {combined_dim}")

    def forward_one(self, image, mode='embedding'):
        """
        Processes a single image through both branches and fuses the features.

        Args:
            image (torch.Tensor): The input image batch.
            mode (str): 'embedding' to return the final L2-normalized embedding, or
                'representation' to return the pre-normalized features. Defaults to 'embedding'.

        Returns:
            torch.Tensor: The fused feature vector.
        """
        visual_embedding = self.visual_backbone(image)
        global_embedding = self.global_backbone(image)
        combined_embedding = torch.cat([visual_embedding, global_embedding], dim=1)
        representation = self.fusion_head(combined_embedding)
        if mode == 'representation':
            return representation
        final_embedding = F.normalize(representation, p=2, dim=1)
        return final_embedding

    def forward(self, input1, input2):
        """
        Computes a similarity score between two images using the hybrid embeddings.

        Args:
            input1 (torch.Tensor): The first image batch.
            input2 (torch.Tensor): The second image batch.

        Returns:
            torch.Tensor: A tensor of similarity scores, one for each pair in the batch.
        """
        emb1 = self.forward_one(input1, mode='embedding')
        emb2 = self.forward_one(input2, mode='embedding')
        euc_dist = F.pairwise_distance(emb1, emb2, p=2, eps=1e-6)
        cos_dist = 1 - F.cosine_similarity(emb1, emb2, eps=1e-6)
        distances = torch.cat((euc_dist.unsqueeze(1), cos_dist.unsqueeze(1)), dim=1)
        similarity_score = self.similarity_head(distances)
        return similarity_score.squeeze(dim=1)

class TripletMSBNetwork(nn.Module):
    """
    A Siamese network using the MSB_Backbone, designed for training with TripletLoss.

    It processes images through the MSB backbone and a fully connected head to
    produce L2-normalized embeddings suitable for metric learning.
    """
    def __init__(self):
        super(TripletMSBNetwork, self).__init__()
        self.backbone = MSB_Backbone()
        self.fc_head = nn.Sequential(
            nn.Linear(640, 1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(1024, 4096)
        )
    def forward_one(self, x):
        output = self.backbone(x)
        output = self.fc_head(output)
        output = F.normalize(output, p=2, dim=1)
        return output
    def forward(self, input1, input2, input3=None):
        output1 = self.forward_one(input1)
        output2 = self.forward_one(input2)
        if input3 is not None:
            output3 = self.forward_one(input3)
            return output1, output2, output3
        return output1, output2

class GATEncoder(nn.Module):
    """
    A Graph Attention Network (GAT) encoder for generating graph-level embeddings.

    Args:
        node_feature_dim (int): Dimensionality of node features.
        embedding_dim (int): Dimensionality of the output graph embedding.
        heads (int): Number of attention heads in GAT layers.
        dropout (float): Dropout rate.
    """
    def __init__(self, node_feature_dim, embedding_dim, heads=4, dropout=0.6):
        super().__init__()
        hidden_dim = 256
        self.conv1 = GATConv(node_feature_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
        self.conv3 = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=False, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv3(x, edge_index)
        x = F.elu(x)
        x = global_mean_pool(x, batch) 
        x = self.fc(x)
        return x

class SiameseGNN(nn.Module):
    """
    A Siamese network for graphs, using a GATEncoder.

    It processes anchor, positive, and negative graph triplets to generate embeddings
    for training with a metric learning loss like TripletLoss.

    Args:
        node_feature_dim (int): Dimensionality of node features.
        embedding_dim (int): Dimensionality of the output graph embedding.
    """
    def __init__(self, node_feature_dim, embedding_dim=128):
        super().__init__()
        self.encoder = GATEncoder(node_feature_dim, embedding_dim)

    def forward(self, anchor, positive, negative):
        anchor_embedding = self.encoder(anchor)
        positive_embedding = self.encoder(positive)
        negative_embedding = self.encoder(negative)
        return anchor_embedding, positive_embedding, negative_embedding

class GNNResidualBlock(nn.Module):
    """

    A residual block wrapper for a GNN layer.

    It applies a GNN layer, followed by Layer Normalization, ReLU, and Dropout,
    and adds a residual connection to the input.

    Args:
        gnn_layer: The GNN layer to be wrapped (e.g., GATv2Conv, SplineConv).
        channels (int): The number of output channels from the GNN layer.
        dropout (float): The dropout probability.
    """
    def __init__(self, gnn_layer, channels, dropout=0.2):
        super().__init__()
        self.gnn_layer = gnn_layer
        self.norm = gnn.LayerNorm(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        residual = x
        x_out = self.gnn_layer(x, edge_index, edge_attr=edge_attr)
        x_out = self.norm(x_out)
        x_out = self.relu(x_out)
        x_out = self.dropout(x_out)
        if residual.shape[1] == x_out.shape[1]:
            return x_out + residual
        else:
            return x_out

class StructuralGNN(nn.Module):
    """
    A deep Graph Neural Network for extracting structural features from character graphs.

    This model uses a sequence of SplineConv and GATv2Conv layers within residual
    blocks to learn a rich representation of the graph structure.

    Args:
        node_feature_dim (int): Dimensionality of input node features.
        edge_feature_dim (int): Dimensionality of input edge features.
        embedding_dim (int): Dimensionality of the final output embedding.
    """
    def __init__(self, node_feature_dim, edge_feature_dim, embedding_dim=2048):
        super(StructuralGNN, self).__init__()
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric is required for the StructuralGNN branch.")
        hidden_dim_1 = 256
        hidden_dim_2 = 512
        self.conv1 = GNNResidualBlock(
            gnn.SplineConv(node_feature_dim, hidden_dim_1, dim=edge_feature_dim, kernel_size=5),
            channels=hidden_dim_1
        )
        self.conv2 = GNNResidualBlock(
            gnn.SplineConv(hidden_dim_1, hidden_dim_2, dim=edge_feature_dim, kernel_size=5),
            channels=hidden_dim_2
        )
        self.attn1 = GNNResidualBlock(
            gnn.GATv2Conv(hidden_dim_2, hidden_dim_2, heads=4, concat=False, edge_dim=edge_feature_dim),
            channels=hidden_dim_2
        )
        self.global_pool = gnn.global_mean_pool
        self.representation_head = nn.Sequential(
            nn.Linear(hidden_dim_2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )
        self.projection_head = nn.Linear(1024, embedding_dim)

    def forward(self, data, mode='embedding'):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr if 'edge_attr' in data else None
        edge_attr_for_spline = None
        if edge_attr is not None and edge_attr.numel() > 0:
            edge_attr_for_spline = (edge_attr + 1.0) / 2.0
        x = self.conv1(x, edge_index, edge_attr=edge_attr_for_spline)
        x = self.conv2(x, edge_index, edge_attr=edge_attr_for_spline)
        x = self.attn1(x, edge_index, edge_attr=edge_attr)
        graph_embedding = self.global_pool(x, batch)
        representation = self.representation_head(graph_embedding)
        if (mode == 'representation'):
            return representation
        output_embedding = self.projection_head(representation)
        return F.normalize(output_embedding, p=2, dim=1)

class StructuralGNN_V2(nn.Module):
    """
    An improved version of the StructuralGNN with a deeper and wider architecture.

    This version uses GINEConv layers, which are known to be more expressive, and
    has a larger number of hidden channels for increased capacity.

    Args:
        node_feature_dim (int): Dimensionality of input node features.
        edge_feature_dim (int): Dimensionality of input edge features.
        embedding_dim (int): Dimensionality of the final output embedding.
    """
    def __init__(self, node_feature_dim, edge_feature_dim, embedding_dim=1024):
        super(StructuralGNN_V2, self).__init__()
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric is required for this model.")
        hidden_dim_1 = 512 
        hidden_dim_2 = 768
        final_conv_dim = 1024
        self.conv1 = GNNResidualBlock(
            gnn_layer=gnn.GINEConv(
                nn.Sequential(nn.Linear(node_feature_dim, hidden_dim_1), nn.ReLU(), nn.Linear(hidden_dim_1, hidden_dim_1)),
                edge_dim=edge_feature_dim
            ),
            channels=hidden_dim_1
        )
        self.conv2 = GNNResidualBlock(
            gnn_layer=gnn.GINEConv(
                nn.Sequential(nn.Linear(hidden_dim_1, hidden_dim_2), nn.ReLU(), nn.Linear(hidden_dim_2, hidden_dim_2)),
                edge_dim=edge_feature_dim
            ),
            channels=hidden_dim_2
        )
        self.conv3 = GNNResidualBlock(
            gnn_layer=gnn.GINEConv(
                nn.Sequential(nn.Linear(hidden_dim_2, final_conv_dim), nn.ReLU(), nn.Linear(final_conv_dim, final_conv_dim)),
                edge_dim=edge_feature_dim
            ),
            channels=final_conv_dim
        )
        self.attn1 = GNNResidualBlock(
            gnn_layer=gnn.GATv2Conv(final_conv_dim, final_conv_dim, heads=4, concat=False, edge_dim=edge_feature_dim),
            channels=final_conv_dim
        )
        self.global_pool = gnn.global_mean_pool
        self.representation_head = nn.Sequential(
            nn.Linear(final_conv_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        )
        self.projection_head = nn.Linear(1024, embedding_dim)
        print("Initialized StructuralGNN_V2 (Deeper, Wider, GINEConv)")

    def forward(self, data, mode='embedding'):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr if 'edge_attr' in data else None
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = self.conv3(x, edge_index, edge_attr=edge_attr)
        x = self.attn1(x, edge_index, edge_attr=edge_attr)
        graph_embedding = self.global_pool(x, batch)
        representation = self.representation_head(graph_embedding)
        if (mode == 'representation'):
            return representation
        output_embedding = self.projection_head(representation)
        return F.normalize(output_embedding, p=2, dim=1)

class SiameseStructuralGNN(nn.Module):
    """
    A Siamese wrapper for the StructuralGNN, designed for metric learning.

    Args:
        node_feature_dim (int): Dimensionality of input node features.
        edge_feature_dim (int): Dimensionality of input edge features.
        embedding_dim (int): Dimensionality of the final output embedding.
    """
    def __init__(self, node_feature_dim, edge_feature_dim, embedding_dim):
        super().__init__()
        self.encoder = StructuralGNN(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            embedding_dim=embedding_dim
        )

    def forward(self, anchor, positive, negative):
        anchor_embedding = self.encoder(anchor)
        positive_embedding = self.encoder(positive)
        negative_embedding = self.encoder(negative)
        return anchor_embedding, positive_embedding, negative_embedding

class DualBranchSiameseNetwork(nn.Module):
    """
    A Siamese network with two parallel branches: one for visual features (images)
    and one for structural features (graphs).

    The embeddings from both branches are concatenated and passed through a fusion
    head to produce a final, multi-modal embedding.

    Args:
        node_feature_dim (int): Dimensionality of graph node features.
        edge_feature_dim (int): Dimensionality of graph edge features.
    """
    def __init__(self, node_feature_dim, edge_feature_dim):
        super(DualBranchSiameseNetwork, self).__init__()
        self.visual_backbone = MSB_Backbone()
        visual_embedding_dim = 640
        structural_embedding_dim = 2048
        self.structural_backbone = StructuralGNN(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            embedding_dim=structural_embedding_dim
        )
        combined_dim = visual_embedding_dim + structural_embedding_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(combined_dim, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096)
        )

    def forward_one(self, image, graph_data):
        visual_embedding = self.visual_backbone(image)
        structural_embedding = self.structural_backbone(graph_data)
        combined_embedding = torch.cat([visual_embedding, structural_embedding], dim=1)
        output = self.fusion_head(combined_embedding)
        output = F.normalize(output, p=2, dim=1)
        return output

    def forward(self, input1, input2, input3=None):
        image1, graph1 = input1
        image2, graph2 = input2
        output1 = self.forward_one(image1, graph1)
        output2 = self.forward_one(image2, graph2)
        if input3 is not None:
            image3, graph3 = input3
            output3 = self.forward_one(image3, graph3)
            return output1, output2, output3
        return output1, output2

class PrototypicalGNN(nn.Module):
    """
    A prototypical network that uses a pretrained GNN encoder for few-shot classification.

    It computes a prototype (mean embedding) for each class in a support set.
    During inference, it classifies query graphs by finding the nearest prototype
    in the embedding space.

    Args:
        trained_gnn_encoder (StructuralGNN): A GNN encoder with pretrained weights.
    """
    def __init__(self, trained_gnn_encoder: StructuralGNN):
        super().__init__()
        self.encoder = trained_gnn_encoder
        self.encoder.eval()
        self.prototype_tensor = None
        self.prototype_class_indices = None
        self.class_to_idx = None
        self.idx_to_class = None

    def create_prototype_gallery(self, train_loader, device, method='mean'):
        """
        Computes and stores the prototypes for all classes in the training loader.

        Args:
            train_loader (DataLoader): DataLoader for the support set.
            device (torch.device): The device to perform computations on.
            method (str): The method for calculating prototypes ('mean').
        """
        print(f"Creating GNN prototype gallery using '{method}' method...")
        self.encoder.to(device)
        class_embeddings = defaultdict(list)
        self.class_to_idx = train_loader.dataset.class_to_idx
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
        print("STATUS:Extracting structural features...", file=sys.stderr, flush=True)
        total_items = len(train_loader)
        with torch.no_grad():
            for idx, batch_data in enumerate(train_loader):
                if (idx + 1) % 10 == 0 or (idx + 1) == total_items:
                    percentage = int(((idx + 1) / total_items) * 100)
                    print(f"PROGRESS:{percentage}", file=sys.stderr, flush=True)
                if batch_data is None: continue
                batch_data = batch_data.to(device)
                embeddings = self.encoder(batch_data, mode='embedding')
                labels = batch_data.y.cpu().numpy()
                for i in range(embeddings.size(0)):
                    class_idx = labels[i]
                    class_embeddings[class_idx].append(embeddings[i].cpu())
        print(f"Extracted embeddings for {len(class_embeddings)} classes.")
        print("STATUS:Calculating structural prototypes...", file=sys.stderr, flush=True)
        temp_prototypes = {}
        total_classes = len(class_embeddings.items())
        for idx, (class_idx, embeddings_list) in enumerate(class_embeddings.items()):
            if (idx + 1) % 100 == 0 or (idx + 1) == total_classes:
                percentage = int(((idx + 1) / total_classes) * 100)
                print(f"PROGRESS:{percentage}", file=sys.stderr, flush=True)
            if not embeddings_list: continue
            prototype = torch.mean(torch.stack(embeddings_list), dim=0)
            temp_prototypes[class_idx] = F.normalize(prototype, p=2, dim=0)
        self.prototype_class_indices = sorted(temp_prototypes.keys())
        self.prototype_tensor = torch.stack([temp_prototypes[cid] for cid in self.prototype_class_indices]).to(device)
        print(f"GNN Prototype gallery created with {self.prototype_tensor.shape[0]} prototypes.")

    def forward(self, query_graph_batch):
        """
        Classifies a batch of query graphs against the stored prototypes.

        Args:
            query_graph_batch: A batch of query graphs from a PyG DataLoader.

        Returns:
            tuple[torch.Tensor, list]: A tuple containing the similarity scores for each class
            and the list of corresponding class indices.
        """
        if self.prototype_tensor is None:
            raise RuntimeError("GNN prototype gallery has not been created.")
        device = self.prototype_tensor.device
        query_graph_batch = query_graph_batch.to(device)
        with torch.no_grad():
            query_embeddings = self.encoder(query_graph_batch, mode='embedding')
            cos_sim = F.linear(query_embeddings, self.prototype_tensor)
            scores = (cos_sim + 1.0) / 2.0
        return scores, self.prototype_class_indices

class PrototypicalHybridSSN(nn.Module):
    """
    A prototypical network that uses a pretrained HybridSSN model for classification.

    It computes a prototype (mean embedding) for each class in a support set.
    During inference, it classifies query images by finding the nearest prototype.

    Args:
        trained_hybrid_ssn_model (HybridSSN): A HybridSSN with pretrained weights.
    """
    def __init__(self, trained_hybrid_ssn_model):
        super().__init__()
        self.hybrid_ssn = trained_hybrid_ssn_model
        self.hybrid_ssn.eval()
        self.prototype_tensor = None
        self.prototype_class_ids = None
        self.class_to_idx = None
        self.idx_to_class = None

    def create_prototype_gallery(self, train_loader, device, method='mean', trim_percent=0.15):
        """
        Computes and stores the prototypes for all classes in the training loader.

        Args:
            train_loader (DataLoader): DataLoader for the support set.
            device (torch.device): The device to perform computations on.
            method (str): The method for calculating prototypes ('mean').
            trim_percent (float): Percentage of outlier embeddings to trim.
        """
        print(f"Creating SSN prototype gallery using '{method}' method...")
        self.hybrid_ssn.to(device)
        class_embeddings = defaultdict(list)
        self.class_to_idx = train_loader.dataset.class_to_idx
        self.idx_to_class = train_loader.dataset.idx_to_class
        print("STATUS:Extracting visual embeddings...", file=sys.stderr, flush=True)
        total_items = len(train_loader)
        with torch.no_grad():
            for idx, (images, class_ids_str, _, _) in enumerate(train_loader):
                if (idx + 1) % 10 == 0 or (idx + 1) == total_items:
                    percentage = int(((idx + 1) / total_items) * 100)
                    print(f"PROGRESS:{percentage}", file=sys.stderr, flush=True)
                images = images.to(device)
                embeddings = self.hybrid_ssn.forward_one(images)
                for i in range(len(class_ids_str)):
                    class_embeddings[class_ids_str[i]].append(embeddings[i].cpu())
        print(f"Extracted embeddings for {len(class_embeddings)} classes.")
        print("STATUS:Calculating visual prototypes...", file=sys.stderr, flush=True)
        total_classes = len(class_embeddings.items())
        temp_prototypes = {}
        for idx, (class_id, embeddings_list) in enumerate(class_embeddings.items()):
            if (idx + 1) % 100 == 0 or (idx + 1) == total_classes:
                percentage = int(((idx + 1) / total_classes) * 100)
                print(f"PROGRESS:{percentage}", file=sys.stderr, flush=True)
            if not embeddings_list: continue
            all_embeddings = torch.stack(embeddings_list)
            prototype = torch.mean(all_embeddings, dim=0)
            temp_prototypes[class_id] = F.normalize(prototype, p=2, dim=0)
        self.prototype_class_ids = sorted(temp_prototypes.keys())
        self.prototype_tensor = torch.stack([temp_prototypes[cid] for cid in self.prototype_class_ids]).to(device)
        print(f"SSN Prototype gallery created with {self.prototype_tensor.shape[0]} prototypes.")

    def forward(self, query_image_batch):
        """
        Classifies a batch of query images against the stored prototypes.

        Args:
            query_image_batch (torch.Tensor): A batch of query images.

        Returns:
            tuple[torch.Tensor, list]: A tuple containing the similarity scores for each class
            and the list of corresponding class string IDs.
        """
        if self.prototype_tensor is None:
            raise RuntimeError("SSN prototype gallery has not been created.")
        device = self.prototype_tensor.device
        query_image_batch = query_image_batch.to(device)
        with torch.no_grad():
            query_embeddings = self.hybrid_ssn.forward_one(query_image_batch)
            cos_sim = F.linear(query_embeddings, self.prototype_tensor)
            scores = (cos_sim + 1.0) / 2.0
        return scores, self.prototype_class_ids

class PrototypicalDualBranch(nn.Module):
    """
    A dual-branch prototypical network that fuses scores from visual and structural models.

    It takes a pretrained PrototypicalHybridSSN and a PrototypicalGNN, aligns their
    outputs, and computes a weighted average of their similarity scores for a final prediction.

    Args:
        proto_ssn (PrototypicalHybridSSN): The pretrained visual prototypical network.
        proto_gnn (PrototypicalGNN): The pretrained structural prototypical network.
        ssn_weight (float): The weight to apply to the SSN scores during fusion.
    """
    def __init__(self, proto_ssn: PrototypicalHybridSSN, proto_gnn: PrototypicalGNN, ssn_weight=0.5):
        super().__init__()
        self.proto_ssn = proto_ssn
        self.proto_gnn = proto_gnn
        self.ssn_weight = ssn_weight
        self.gnn_weight = 1.0 - ssn_weight
        self.rejection_threshold = 0.0
        self.proto_ssn.eval()
        self.proto_gnn.eval()
        if self.proto_ssn.class_to_idx.keys() != self.proto_gnn.class_to_idx.keys():
            raise ValueError("Class mappings between SSN and GNN models are not identical.")
        self.class_to_idx = self.proto_ssn.class_to_idx
        self.idx_to_class = self.proto_ssn.idx_to_class
        self.num_classes = len(self.class_to_idx)
        print("\n--- PrototypicalDualBranch Initialized (Corrected Fusion) ---")
        print(f"Fusion weights: SSN = {self.ssn_weight:.2f}, GNN = {self.gnn_weight:.2f}")
        print(f"Operating on {self.num_classes} shared classes.")
        print("------------------------------------------------------------")

    def set_rejection_threshold(self, threshold: float):
        """
        Sets the confidence threshold for open-set rejection.

        Args:
            threshold (float): The minimum score for a prediction to be considered valid.
        """
        print(f"Open-set rejection threshold set to: {threshold:.4f}")
        self.rejection_threshold = threshold

    def _fuse_scores(self, query_image_batch, query_graph_batch):
        device = next(self.proto_ssn.parameters()).device
        batch_size = query_image_batch.shape[0]
        ssn_scores, ssn_class_ids = self.proto_ssn(query_image_batch.to(device))
        gnn_scores, gnn_class_indices = self.proto_gnn(query_graph_batch.to(device))
        aligned_ssn_scores = torch.zeros(batch_size, self.num_classes, device=device)
        aligned_gnn_scores = torch.zeros(batch_size, self.num_classes, device=device)
        ssn_global_indices = torch.tensor([self.class_to_idx[cid] for cid in ssn_class_ids], device=device).long()
        gnn_global_indices = torch.tensor(gnn_class_indices, device=device).long()
        aligned_ssn_scores.scatter_(1, ssn_global_indices.unsqueeze(0).expand(batch_size, -1), ssn_scores)
        aligned_gnn_scores.scatter_(1, gnn_global_indices.unsqueeze(0).expand(batch_size, -1), gnn_scores)
        fused_scores = (self.ssn_weight * aligned_ssn_scores) + (self.gnn_weight * aligned_gnn_scores)
        return fused_scores

    def forward(self, query_image, query_graph, top_k=5):
        """
        Performs a forward pass for a single query and returns top-k predictions.

        Args:
            query_image (torch.Tensor): The query image tensor.
            query_graph: The query graph data object.
            top_k (int): The number of top predictions to return.

        Returns:
            list[dict]: A list of prediction dictionaries, each with 'class_id' and 'score'.
        """
        fused_scores = self._fuse_scores(query_image, query_graph)
        top_scores, top_indices = torch.topk(fused_scores, k=top_k, dim=1)
        top_scores = top_scores.squeeze(0)
        top_indices = top_indices.squeeze(0)
        if top_scores[0].item() < self.rejection_threshold:
            return [{'class_id': 'Unknown', 'score': top_scores[0].item()}]
        predictions = []
        for i in range(top_k):
            score = top_scores[i].item()
            class_idx = top_indices[i].item()
            class_id_str = self.idx_to_class[class_idx]
            predictions.append({'class_id': class_id_str, 'score': score})
        return predictions

    def forward_batch(self, query_image_batch, query_graph_batch):
        """
        Performs a forward pass for a batch of queries, returning predicted indices and scores.

        Args:
            query_image_batch (torch.Tensor): The batch of query images.
            query_graph_batch: The batch of query graphs.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The predicted class indices and the full fused score tensor.
        """
        fused_scores = self._fuse_scores(query_image_batch, query_graph_batch)
        predicted_indices = torch.argmax(fused_scores, dim=1)
        return predicted_indices, fused_scores

class TrainableFusionModel(nn.Module):
    """
    A trainable model that fuses features from frozen SSN and GNN backbones.

    It takes pre-trained SSN and GNN models, freezes their weights, and trains a
    new classification head on top of their concatenated feature representations.

    Args:
        ssn_model (HybridSSN): A pretrained HybridSSN model.
        gnn_model (StructuralGNN_V2): A pretrained StructuralGNN_V2 model.
        num_classes (int): The number of output classes for the classifier.
        ssn_feature_dim (int): The dimension of the SSN feature representation.
        gnn_feature_dim (int): The dimension of the GNN feature representation.
    """
    def __init__(self, ssn_model: HybridSSN, gnn_model: StructuralGNN_V2, num_classes: int, ssn_feature_dim: int = 1024, gnn_feature_dim: int = 1024):
        super().__init__()
        self.ssn_backbone = ssn_model
        self.gnn_backbone = gnn_model
        print("Freezing SSN and GNN backbone parameters...")
        for param in self.ssn_backbone.parameters():
            param.requires_grad = False
        for param in self.gnn_backbone.parameters():
            param.requires_grad = False
        self.ssn_backbone.eval()
        self.gnn_backbone.eval()
        combined_feature_dim = ssn_feature_dim + gnn_feature_dim
        self.fusion_classifier = nn.Sequential(
            nn.BatchNorm1d(combined_feature_dim),
            nn.Linear(combined_feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        print(f"TrainableFusionModel initialized. Combined feature dim: {combined_feature_dim}. Num classes: {num_classes}.")
        print("Only the 'fusion_classifier' parameters will be trained.")

    def forward(self, image_data, graph_data):
        ssn_features = self.ssn_backbone.forward_one(image_data, mode='representation')
        gnn_features = self.gnn_backbone(graph_data, mode='representation')
        fused_features = torch.cat([ssn_features, gnn_features], dim=1)
        logits = self.fusion_classifier(fused_features)
        return logits

class TrainableAttentionFusionModel(nn.Module):
    """
    A trainable model that fuses features using a learned attention mechanism.

    This model learns to assign different weights to the visual (SSN) and structural
    (GNN) features before combining them. It uses concatenation of weighted features
    to prevent attention collapse and ensure gradients flow to both branches.

    Args:
        ssn_model (HybridSSN): A pretrained HybridSSN model.
        gnn_model (StructuralGNN_V2): A pretrained StructuralGNN_V2 model.
        num_classes (int): The number of output classes.
        ssn_feature_dim (int): The dimension of the SSN feature representation.
        gnn_feature_dim (int): The dimension of the GNN feature representation.
    """
    def __init__(self, ssn_model: HybridSSN, gnn_model: StructuralGNN_V2, num_classes: int, ssn_feature_dim: int = 1024, gnn_feature_dim: int = 1024):
        super().__init__()
        self.ssn_backbone = ssn_model
        self.gnn_backbone = gnn_model
        
        print("Freezing SSN and GNN backbone parameters by default...")
        for param in self.ssn_backbone.parameters():
            param.requires_grad = False
        for param in self.gnn_backbone.parameters():
            param.requires_grad = False
            
        self.ssn_backbone.eval()
        self.gnn_backbone.eval()

        attention_input_dim = ssn_feature_dim + gnn_feature_dim
        
        self.attention_network = nn.Sequential(
            nn.BatchNorm1d(attention_input_dim),
            nn.Linear(attention_input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2)
        )
        
        fused_feature_dim = ssn_feature_dim + gnn_feature_dim
        
        self.fusion_classifier = nn.Sequential(
            nn.BatchNorm1d(fused_feature_dim),
            nn.Linear(fused_feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        print(f"TrainableAttentionFusionModel initialized (Robust Concatenation). Fused feature dim: {fused_feature_dim}. Num classes: {num_classes}.")

    def forward(self, image_data, graph_data):
        ssn_features = self.ssn_backbone.forward_one(image_data, mode='representation')
        gnn_features = self.gnn_backbone(graph_data, mode='representation')

        features_for_attention = torch.cat([ssn_features, gnn_features], dim=1)
        attention_scores = self.attention_network(features_for_attention)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        w_ssn = attention_weights[:, 0].unsqueeze(1)
        w_gnn = attention_weights[:, 1].unsqueeze(1)
        
        attention_fused_features = torch.cat([w_ssn * ssn_features, w_gnn * gnn_features], dim=1)
        
        logits = self.fusion_classifier(attention_fused_features)
        
        return logits, attention_weights

class TrainableCrossAttentionFusionModel(nn.Module):
    """
    Fuses features using a cross-attention mechanism.

    The visual (SSN) features act as a query to attend to the structural (GNN)
    features (key/value). This creates a context-aware structural representation
    that is then fused with the original visual features for classification.

    Args:
        ssn_model (HybridSSN): Pretrained visual model.
        gnn_model (StructuralGNN_V2): Pretrained structural model.
        num_classes (int): Number of output classes.
        ssn_feature_dim (int): Dimension of SSN features.
        gnn_feature_dim (int): Dimension of GNN features.
        projection_dim (int): Common dimension for attention.
        nhead (int): Number of attention heads.
        dropout (float): Dropout rate.
    """
    def __init__(self, ssn_model: HybridSSN, gnn_model: StructuralGNN_V2, num_classes: int, ssn_feature_dim: int = 1024, gnn_feature_dim: int = 1024, projection_dim: int = 512, nhead: int = 8, dropout: float = 0.2):
        super().__init__()
        self.ssn_backbone = ssn_model
        self.gnn_backbone = gnn_model
        
        print("Freezing SSN and GNN backbone parameters by default...")
        for param in self.ssn_backbone.parameters():
            param.requires_grad = False
        for param in self.gnn_backbone.parameters():
            param.requires_grad = False
        self.ssn_backbone.eval()
        self.gnn_backbone.eval()

        self.ssn_proj = nn.Linear(ssn_feature_dim, projection_dim)
        self.gnn_proj = nn.Linear(gnn_feature_dim, projection_dim)

        self.cross_attention = nn.MultiheadAttention(embed_dim=projection_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        
        self.norm1 = nn.LayerNorm(projection_dim)
        self.norm2 = nn.LayerNorm(projection_dim)
        self.ffn = nn.Sequential(
            nn.Linear(projection_dim, projection_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim * 2, projection_dim),
        )

        fused_feature_dim = ssn_feature_dim + projection_dim
        self.fusion_classifier = nn.Sequential(
            nn.BatchNorm1d(fused_feature_dim),
            nn.Linear(fused_feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        print(f"TrainableCrossAttentionFusionModel initialized. Fused feature dim: {fused_feature_dim}. Num classes: {num_classes}.")

    def forward(self, image_data, graph_data):
        ssn_features = self.ssn_backbone.forward_one(image_data, mode='representation')
        gnn_features = self.gnn_backbone(graph_data, mode='representation')

        ssn_proj_features = self.ssn_proj(ssn_features)
        gnn_proj_features = self.gnn_proj(gnn_features)
        
        ssn_q = ssn_proj_features.unsqueeze(1)
        gnn_kv = gnn_proj_features.unsqueeze(1)

        attn_output, attn_weights = self.cross_attention(query=ssn_q, key=gnn_kv, value=gnn_kv)
        
        x = self.norm1(ssn_q + attn_output)
        
        ffn_output = self.ffn(x)
        
        contextual_gnn_features = self.norm2(x + ffn_output)
        
        contextual_gnn_features = contextual_gnn_features.squeeze(1)

        final_fused_features = torch.cat([ssn_features, contextual_gnn_features], dim=1)
        
        logits = self.fusion_classifier(final_fused_features)
        
        return logits, attn_weights

class TrainableSymmetricCrossAttentionFusionModel(nn.Module):
    """
    Fuses features using a symmetric cross-attention mechanism.

    This model performs cross-attention in both directions:
    1. Visual (SSN) features query structural (GNN) features.
    2. Structural (GNN) features query visual (SSN) features.
    The two resulting context-aware feature vectors are then concatenated and
    fed into a final classifier.

    Args:
        ssn_model (HybridSSN): Pretrained visual model.
        gnn_model (StructuralGNN_V2): Pretrained structural model.
        num_classes (int): Number of output classes.
        ssn_feature_dim (int): Dimension of SSN features.
        gnn_feature_dim (int): Dimension of GNN features.
        projection_dim (int): Common dimension for attention.
        nhead (int): Number of attention heads.
        dropout (float): Dropout rate.
    """
    def __init__(self, ssn_model: HybridSSN, gnn_model: StructuralGNN_V2, num_classes: int, ssn_feature_dim: int = 1024, gnn_feature_dim: int = 1024, projection_dim: int = 512, nhead: int = 8, dropout: float = 0.2):
        super().__init__()
        self.ssn_backbone = ssn_model
        self.gnn_backbone = gnn_model
        
        print("Freezing SSN and GNN backbone parameters by default...")
        for param in self.ssn_backbone.parameters():
            param.requires_grad = False
        for param in self.gnn_backbone.parameters():
            param.requires_grad = False
        self.ssn_backbone.eval()
        self.gnn_backbone.eval()

        self.ssn_proj = nn.Linear(ssn_feature_dim, projection_dim)
        self.gnn_proj = nn.Linear(gnn_feature_dim, projection_dim)

        self.ssn_queries_gnn_attention = nn.MultiheadAttention(embed_dim=projection_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.gnn_queries_ssn_attention = nn.MultiheadAttention(embed_dim=projection_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        
        self.norm_s1 = nn.LayerNorm(projection_dim)
        self.norm_s2 = nn.LayerNorm(projection_dim)
        self.ffn_s = nn.Sequential(
            nn.Linear(projection_dim, projection_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(projection_dim * 2, projection_dim)
        )
        
        self.norm_g1 = nn.LayerNorm(projection_dim)
        self.norm_g2 = nn.LayerNorm(projection_dim)
        self.ffn_g = nn.Sequential(
            nn.Linear(projection_dim, projection_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(projection_dim * 2, projection_dim)
        )

        fused_feature_dim = projection_dim + projection_dim
        self.fusion_classifier = nn.Sequential(
            nn.BatchNorm1d(fused_feature_dim),
            nn.Linear(fused_feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        print(f"TrainableSymmetricCrossAttentionFusionModel initialized. Fused feature dim: {fused_feature_dim}. Num classes: {num_classes}.")	

    def forward(self, image_data, graph_data, return_embedding=False):
        ssn_features = self.ssn_backbone.forward_one(image_data, mode='representation')
        gnn_features = self.gnn_backbone(graph_data, mode='representation')

        ssn_proj = self.ssn_proj(ssn_features).unsqueeze(1)
        gnn_proj = self.gnn_proj(gnn_features).unsqueeze(1)
        
        attn_output_g, attn_weights_g = self.ssn_queries_gnn_attention(query=ssn_proj, key=gnn_proj, value=gnn_proj)
        x_g = self.norm_s1(ssn_proj + attn_output_g)
        ffn_output_g = self.ffn_s(x_g)
        contextual_gnn_features = self.norm_s2(x_g + ffn_output_g).squeeze(1)

        attn_output_s, attn_weights_s = self.gnn_queries_ssn_attention(query=gnn_proj, key=ssn_proj, value=ssn_proj)
        x_s = self.norm_g1(gnn_proj + attn_output_s)
        ffn_output_s = self.ffn_g(x_s)
        contextual_ssn_features = self.norm_g2(x_s + ffn_output_s).squeeze(1)

        final_fused_features = torch.cat([contextual_ssn_features, contextual_gnn_features], dim=1)
        if return_embedding:
            return final_fused_features        

        logits = self.fusion_classifier(final_fused_features)
        
        avg_attn_weights = (attn_weights_g + attn_weights_s) / 2.0
        return logits, avg_attn_weights

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.

    Args:
        smoothing (float): The smoothing factor (0.0 means no smoothing).
    """
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        assert smoothing < 1.0
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, x, target):
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

class ContrastiveLoss(nn.Module):
    """
    Calculates the contrastive loss.

    This loss encourages positive pairs to have a small distance and negative
    pairs to have a distance greater than a specified margin.

    Args:
        margin (float): The margin for negative pairs.
    """
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        loss_positive = torch.pow(euclidean_distance, 2)
        loss_negative = torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        loss_contrastive = label * loss_positive + (1 - label) * loss_negative
        return torch.mean(loss_contrastive)

class TripletLoss(nn.Module):
    """
    Calculates the triplet margin loss.

    This loss encourages the distance between the anchor and positive to be smaller
    than the distance between the anchor and negative by at least a margin.

    Args:
        margin (float): The margin between positive and negative distances.
    """
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
    def forward(self, anchor, positive, negative):
        distance_positive = F.pairwise_distance(anchor, positive, keepdim=True)
        distance_negative = F.pairwise_distance(anchor, negative, keepdim=True)
        losses = torch.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

class SoftSimilarityContrastLoss(nn.Module):
    """
    A soft contrastive loss based on similarity scores.

    This loss encourages the similarity score of positive pairs to be above a
    high threshold (a) and the score of negative pairs to be below a low
    threshold (b).

    Args:
        a (float): The lower bound for positive pair similarity.
        b (float): The upper bound for negative pair similarity.
    """
    def __init__(self, a=0.9, b=0.1):
        super(SoftSimilarityContrastLoss, self).__init__()
        self.a = a
        self.b = b
    def forward(self, similarity_score, label):
        loss_positive = torch.relu(self.a - similarity_score)
        loss_negative = torch.relu(similarity_score - self.b)
        loss = label * loss_positive + (1 - label) * loss_negative
        return loss.mean()

class ProxyAnchorLoss(nn.Module):
    """
    Implements the Proxy-Anchor loss for deep metric learning.

    This loss uses learnable class proxies instead of relying on mini-batch sampling.
    It optimizes by pulling each sample towards its corresponding positive proxy
    while pushing it away from all negative proxies.

    Args:
        num_classes (int): The total number of classes.
        embedding_dim (int): The dimensionality of the embedding space.
        margin (float): The margin parameter for the loss.
        alpha (float): The scaling factor for the loss.
    """
    def __init__(self, num_classes, embedding_dim, margin=0.5, alpha=32):
        super(ProxyAnchorLoss, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.alpha = alpha
        self.proxies = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')

    def forward(self, embeddings, labels):
        proxies_norm = F.normalize(self.proxies, p=2, dim=1)
        cos_sim = F.linear(embeddings, proxies_norm)
        one_hot_labels = torch.zeros_like(cos_sim)
        one_hot_labels.scatter_(1, labels.unsqueeze(-1), 1)
        pos_mask = one_hot_labels.bool()
        pos_sim = cos_sim[pos_mask]
        neg_mask = ~pos_mask
        neg_sim = cos_sim[neg_mask].view(embeddings.size(0), -1)
        loss_pos_per_sample = F.softplus(self.alpha * (self.margin - pos_sim))
        lse_neg = torch.logsumexp(self.alpha * (neg_sim + self.margin), dim=1)
        loss_neg_per_sample = F.softplus(lse_neg)
        loss_pos = loss_pos_per_sample / self.alpha
        loss_neg = loss_neg_per_sample / self.alpha
        loss = (loss_pos + loss_neg).mean()
        return loss

class SupConLoss(nn.Module):
    """
    Implements the Supervised Contrastive Learning loss.

    This loss extends self-supervised contrastive loss to the supervised setting.
    For a given anchor, it pulls all samples from the same class (positives) closer
    and pushes samples from all other classes (negatives) further away.

    Args:
        temperature (float): The temperature parameter to scale logits.
        contrast_mode (str): 'all' to use all samples as anchors, 'one' to use one view.
        base_temperature (float): Base temperature for normalization.
    """
    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = features.device
        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...], at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size * anchor_count).view(-1, 1).to(device), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()
        return loss