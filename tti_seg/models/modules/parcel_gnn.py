"""
Parcel-Level Graph Neural Network

Models spatial relationships between agricultural parcels using GNN.

Key components:
1. Graph construction from field boundaries
2. Node features (aggregated pixel predictions)
3. Edge features (boundary relationships, distances)
4. Message passing for spatial reasoning
5. Graph-to-pixel refinement

References:
- "Graph-based Parcellated Image Segmentation" (2021)
- "Deep Graph Convolutional Networks for Satellite Image Segmentation" (2020)
"""

from typing import Dict, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, MessagePassing
from torch_geometric.data import Data, Batch
import numpy as np


class ParcelGNN(nn.Module):
    """
    Graph Neural Network for parcel-level reasoning.

    Workflow:
    1. Extract superpixels/parcels from image
    2. Build graph (nodes = parcels, edges = adjacency)
    3. Aggregate pixel features to parcel features
    4. Apply GNN for spatial reasoning
    5. Propagate parcel predictions back to pixels

    Example:
        >>> gnn = ParcelGNN(
        ...     in_channels=256,
        ...     hidden_channels=128,
        ...     num_classes=20,
        ... )
        >>> features = torch.rand(2, 256, 56, 56)
        >>> parcels = torch.randint(0, 100, (2, 56, 56))
        >>> refined = gnn(features, parcels)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_classes: int = 20,
        num_gnn_layers: int = 3,
        gnn_type: str = "gat",  # "gcn", "gat", "sage"
        use_edge_features: bool = True,
        dropout: float = 0.1,
    ):
        """
        Initialize Parcel GNN.

        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden dimension for GNN
            num_classes: Number of segmentation classes
            num_gnn_layers: Number of GNN layers
            gnn_type: Type of GNN ("gcn", "gat", "sage")
            use_edge_features: Use edge features in message passing
            dropout: Dropout rate
        """
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.num_gnn_layers = num_gnn_layers
        self.use_edge_features = use_edge_features

        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        # GNN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            if gnn_type == "gcn":
                self.gnn_layers.append(
                    GCNConv(hidden_channels, hidden_channels)
                )
            elif gnn_type == "gat":
                self.gnn_layers.append(
                    GATConv(
                        hidden_channels,
                        hidden_channels,
                        heads=4,
                        dropout=dropout,
                        concat=False,
                    )
                )
            elif gnn_type == "sage":
                from torch_geometric.nn import SAGEConv
                self.gnn_layers.append(
                    SAGEConv(hidden_channels, hidden_channels)
                )

        # Edge feature encoder (if using edge features)
        if use_edge_features:
            self.edge_encoder = nn.Sequential(
                nn.Linear(4, hidden_channels // 4),  # [distance, boundary_strength, area_ratio, class_diff]
                nn.ReLU(inplace=True),
                nn.Linear(hidden_channels // 4, hidden_channels // 4),
            )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

        # Pixel-parcel refinement
        self.refinement = nn.Conv2d(
            in_channels + num_classes,
            num_classes,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        features: torch.Tensor,
        parcels: torch.Tensor,
        pixel_predictions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through Parcel GNN.

        Args:
            features: Pixel features [B, C, H, W]
            parcels: Parcel ID map [B, H, W] (values 0 to num_parcels-1)
            pixel_predictions: Initial pixel predictions [B, num_classes, H, W] (optional)

        Returns:
            Refined predictions [B, num_classes, H, W]
        """
        B, C, H, W = features.shape

        # Project features
        features = self.feature_proj(features)

        # Process each image in batch
        refined_predictions = []
        for b in range(B):
            parcel_map = parcels[b]  # [H, W]
            feat = features[b]  # [C, H, W]

            # Build graph from parcels
            graph_data = self._build_graph(
                feat,
                parcel_map,
                pixel_predictions[b] if pixel_predictions is not None else None,
            )

            # Apply GNN
            node_features = graph_data.x  # [num_parcels, hidden_channels]
            edge_index = graph_data.edge_index

            for gnn_layer in self.gnn_layers:
                node_features = gnn_layer(node_features, edge_index)
                node_features = F.relu(node_features)

            # Predict per-parcel classes
            parcel_logits = self.output_proj(node_features)  # [num_parcels, num_classes]

            # Map parcel predictions back to pixels
            pixel_logits = self._parcels_to_pixels(
                parcel_logits,
                parcel_map,
                H, W,
            )  # [num_classes, H, W]

            # Refine with original features
            combined = torch.cat([feat, pixel_logits], dim=0)
            refined = self.refinement(combined.unsqueeze(0)).squeeze(0)

            refined_predictions.append(refined)

        # Stack batch
        refined_predictions = torch.stack(refined_predictions, dim=0)

        return refined_predictions

    def _build_graph(
        self,
        features: torch.Tensor,
        parcel_map: torch.Tensor,
        pixel_predictions: Optional[torch.Tensor] = None,
    ) -> Data:
        """
        Build graph from parcel map.

        Args:
            features: Pixel features [C, H, W]
            parcel_map: Parcel IDs [H, W]
            pixel_predictions: Pixel predictions [num_classes, H, W] (optional)

        Returns:
            Graph data object
        """
        C, H, W = features.shape
        device = features.device

        # Get unique parcels
        parcel_ids = torch.unique(parcel_map)
        num_parcels = len(parcel_ids)

        # Aggregate features per parcel
        node_features = []
        for pid in parcel_ids:
            mask = (parcel_map == pid)  # [H, W]

            # Average pool features within parcel
            parcel_feat = features[:, mask].mean(dim=1)  # [C]

            # Optionally include predicted class distribution
            if pixel_predictions is not None:
                pred_dist = pixel_predictions[:, mask].mean(dim=1)  # [num_classes]
                parcel_feat = torch.cat([parcel_feat, pred_dist], dim=0)

            node_features.append(parcel_feat)

        node_features = torch.stack(node_features, dim=0)  # [num_parcels, C]

        # Build edges (8-connectivity)
        edge_index = self._build_adjacency(parcel_map, parcel_ids)

        # Create graph data
        graph_data = Data(
            x=node_features,
            edge_index=edge_index,
        )

        return graph_data

    def _build_adjacency(
        self,
        parcel_map: torch.Tensor,
        parcel_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build adjacency matrix from parcel map.

        Args:
            parcel_map: Parcel IDs [H, W]
            parcel_ids: Unique parcel IDs [num_parcels]

        Returns:
            Edge index [2, num_edges]
        """
        H, W = parcel_map.shape
        device = parcel_map.device

        # Create ID to index mapping
        id_to_idx = {pid.item(): idx for idx, pid in enumerate(parcel_ids)}

        # Find adjacent parcels
        edges = set()

        # Horizontal neighbors
        for i in range(H):
            for j in range(W - 1):
                p1 = parcel_map[i, j].item()
                p2 = parcel_map[i, j + 1].item()
                if p1 != p2:
                    idx1, idx2 = id_to_idx[p1], id_to_idx[p2]
                    edges.add((min(idx1, idx2), max(idx1, idx2)))

        # Vertical neighbors
        for i in range(H - 1):
            for j in range(W):
                p1 = parcel_map[i, j].item()
                p2 = parcel_map[i + 1, j].item()
                if p1 != p2:
                    idx1, idx2 = id_to_idx[p1], id_to_idx[p2]
                    edges.add((min(idx1, idx2), max(idx1, idx2)))

        # Diagonal neighbors (optional, for 8-connectivity)
        for i in range(H - 1):
            for j in range(W - 1):
                p1 = parcel_map[i, j].item()
                p2 = parcel_map[i + 1, j + 1].item()
                p3 = parcel_map[i, j + 1].item()
                p4 = parcel_map[i + 1, j].item()

                for pa, pb in [(p1, p2), (p3, p4)]:
                    if pa != pb:
                        idx1, idx2 = id_to_idx[pa], id_to_idx[pb]
                        edges.add((min(idx1, idx2), max(idx1, idx2)))

        # Convert to tensor (undirected graph)
        if len(edges) == 0:
            # No edges (single parcel)
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        else:
            edges = list(edges)
            # Add both directions
            edges_bidirectional = edges + [(b, a) for a, b in edges]
            edge_index = torch.tensor(edges_bidirectional, dtype=torch.long, device=device).t()

        return edge_index

    def _parcels_to_pixels(
        self,
        parcel_logits: torch.Tensor,
        parcel_map: torch.Tensor,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """
        Map parcel predictions back to pixels.

        Args:
            parcel_logits: Per-parcel logits [num_parcels, num_classes]
            parcel_map: Parcel ID map [H, W]
            H: Output height
            W: Output width

        Returns:
            Pixel logits [num_classes, H, W]
        """
        device = parcel_logits.device
        num_classes = parcel_logits.shape[1]

        # Initialize output
        pixel_logits = torch.zeros(num_classes, H, W, device=device)

        # Get unique parcels
        parcel_ids = torch.unique(parcel_map)

        # Map each parcel to its pixels
        for idx, pid in enumerate(parcel_ids):
            mask = (parcel_map == pid)
            pixel_logits[:, mask] = parcel_logits[idx].unsqueeze(1)

        return pixel_logits


class BoundaryRefinement(nn.Module):
    """
    Refine segmentation boundaries using field parcels.

    Uses parcel boundaries to guide segmentation refinement.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        boundary_weight: float = 0.5,
    ):
        """
        Initialize boundary refinement.

        Args:
            in_channels: Input feature channels
            num_classes: Number of classes
            boundary_weight: Weight for boundary loss
        """
        super().__init__()

        self.boundary_weight = boundary_weight

        # Boundary detection
        self.boundary_detector = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Boundary-aware refinement
        self.refiner = nn.Sequential(
            nn.Conv2d(num_classes + 1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(
        self,
        features: torch.Tensor,
        predictions: torch.Tensor,
        parcel_boundaries: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Refine predictions with boundary awareness.

        Args:
            features: Input features [B, C, H, W]
            predictions: Initial predictions [B, num_classes, H, W]
            parcel_boundaries: Ground truth boundaries [B, 1, H, W] (optional)

        Returns:
            Tuple of (refined_predictions, boundary_map)
        """
        # Detect boundaries
        boundary_map = self.boundary_detector(features)

        # Combine predictions with boundary map
        combined = torch.cat([predictions, boundary_map], dim=1)

        # Refine
        refined = self.refiner(combined)
        refined = refined + predictions  # Residual

        return refined, boundary_map

    def boundary_loss(
        self,
        predicted_boundaries: torch.Tensor,
        gt_boundaries: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute boundary detection loss.

        Args:
            predicted_boundaries: Predicted boundaries [B, 1, H, W]
            gt_boundaries: Ground truth boundaries [B, 1, H, W]

        Returns:
            Boundary loss
        """
        return F.binary_cross_entropy(
            predicted_boundaries,
            gt_boundaries,
        )
