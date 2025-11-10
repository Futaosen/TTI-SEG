"""
Multi-task loss for combined segmentation and hazard prediction.

Handles training with multiple objectives:
- Pixel-level segmentation (spatial)
- Region-level hazard prediction (non-spatial)
- Optional spatial propagation refinement
"""

from typing import Dict, Optional
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from tti_seg.models.losses.segmentation_loss import SegmentationLoss

logger = logging.getLogger(__name__)


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss combining segmentation and hazard prediction.

    Supports multiple training objectives:
    1. Main segmentation loss (pixel-level)
    2. Hazard prediction loss (region-level)
    3. Optional auxiliary segmentation loss (deep supervision)
    4. Optional spatial propagation refinement loss

    Example:
        >>> loss_fn = MultiTaskLoss(
        ...     seg_loss_weight=1.0,
        ...     hazard_loss_weight=0.5,
        ...     hazard_task="binary",
        ... )
        >>> outputs = {
        ...     "segmentation": torch.rand(2, 2, 128, 128),
        ...     "hazard": torch.rand(2, 2),
        ... }
        >>> targets = {
        ...     "segmentation": torch.randint(0, 2, (2, 128, 128)),
        ...     "hazard": torch.randint(0, 2, (2,)),
        ... }
        >>> loss_dict = loss_fn(outputs, targets)
        >>> total_loss = loss_dict['loss']
    """

    def __init__(
        self,
        seg_loss_weight: float = 1.0,
        hazard_loss_weight: float = 0.5,
        aux_loss_weight: float = 0.4,
        propagation_loss_weight: float = 0.3,
        hazard_task: str = "binary",
        seg_loss_type: str = "ce_dice",
        seg_class_weights: Optional[torch.Tensor] = None,
        hazard_class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
    ):
        """
        Initialize multi-task loss.

        Args:
            seg_loss_weight: Weight for main segmentation loss
            hazard_loss_weight: Weight for hazard prediction loss
            aux_loss_weight: Weight for auxiliary segmentation loss
            propagation_loss_weight: Weight for spatial propagation refinement loss
            hazard_task: Hazard task type ("binary", "multiclass", "regression")
            seg_loss_type: Segmentation loss type ("ce", "dice", "focal", "ce_dice")
            seg_class_weights: Class weights for segmentation
            hazard_class_weights: Class weights for hazard prediction
        """
        super().__init__()

        self.seg_loss_weight = seg_loss_weight
        self.hazard_loss_weight = hazard_loss_weight
        self.aux_loss_weight = aux_loss_weight
        self.propagation_loss_weight = propagation_loss_weight
        self.hazard_task = hazard_task

        # Segmentation loss
        self.seg_criterion = SegmentationLoss(
            loss_type=seg_loss_type,
            class_weights=seg_class_weights,
            ignore_index=ignore_index,
        )

        # Hazard loss (depends on task type)
        if hazard_task == "binary" or hazard_task == "multiclass":
            self.hazard_criterion = nn.CrossEntropyLoss(weight=hazard_class_weights)
        elif hazard_task == "regression":
            self.hazard_criterion = nn.HuberLoss()
        else:
            raise ValueError(f"Unknown hazard_task: {hazard_task}")

        logger.info(
            f"Initialized MultiTaskLoss: "
            f"seg_weight={seg_loss_weight}, hazard_weight={hazard_loss_weight}, "
            f"hazard_task={hazard_task}"
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.

        Args:
            outputs: Model outputs with keys:
                - "segmentation": Segmentation logits [B, num_classes, H, W]
                - "hazard": Hazard predictions [B, num_outputs]
                - "auxiliary": Optional auxiliary segmentation logits
                - "propagated": Optional propagated segmentation logits
            targets: Ground truth with keys:
                - "segmentation": Segmentation labels [B, H, W]
                - "hazard": Hazard labels [B] or [B, 1]
                - (mask is passed separately)
            mask: Optional region mask [B, H, W]

        Returns:
            Dictionary with total loss and individual components:
                {
                    "loss": total_loss,
                    "seg_loss": segmentation_loss,
                    "hazard_loss": hazard_loss,
                    ...
                }
        """
        loss_dict = {}

        # 1. Main segmentation loss
        if "segmentation" in outputs and "segmentation" in targets:
            seg_loss_dict = self.seg_criterion(
                outputs["segmentation"],
                targets["segmentation"],
                mask=mask,
            )
            seg_loss = seg_loss_dict["loss"]
            loss_dict.update({
                "seg_loss": seg_loss,
                **{f"seg_{k}": v for k, v in seg_loss_dict.items() if k != "loss"},
            })
        else:
            seg_loss = torch.tensor(0.0, device=outputs["segmentation"].device)
            loss_dict["seg_loss"] = seg_loss

        # 2. Hazard prediction loss
        if "hazard" in outputs and "hazard" in targets:
            hazard_output = outputs["hazard"]
            hazard_target = targets["hazard"]

            # Handle different target shapes
            if self.hazard_task == "regression":
                if hazard_target.ndim == 1:
                    hazard_target = hazard_target.unsqueeze(1)
                hazard_loss = self.hazard_criterion(hazard_output, hazard_target)
            else:
                # Classification
                if hazard_target.ndim > 1:
                    hazard_target = hazard_target.squeeze(-1)
                hazard_loss = self.hazard_criterion(hazard_output, hazard_target)

            loss_dict["hazard_loss"] = hazard_loss
        else:
            hazard_loss = torch.tensor(0.0, device=seg_loss.device)
            loss_dict["hazard_loss"] = hazard_loss

        # 3. Auxiliary segmentation loss (deep supervision)
        if "auxiliary" in outputs and "segmentation" in targets:
            aux_loss_dict = self.seg_criterion(
                outputs["auxiliary"],
                targets["segmentation"],
                mask=mask,
            )
            aux_loss = aux_loss_dict["loss"]
            loss_dict["aux_loss"] = aux_loss
        else:
            aux_loss = torch.tensor(0.0, device=seg_loss.device)

        # 4. Spatial propagation refinement loss
        if "propagated" in outputs and "segmentation" in targets:
            prop_loss_dict = self.seg_criterion(
                outputs["propagated"],
                targets["segmentation"],
                mask=mask,
            )
            prop_loss = prop_loss_dict["loss"]
            loss_dict["propagation_loss"] = prop_loss
        else:
            prop_loss = torch.tensor(0.0, device=seg_loss.device)

        # 5. Compute total weighted loss
        total_loss = (
            self.seg_loss_weight * seg_loss
            + self.hazard_loss_weight * hazard_loss
            + self.aux_loss_weight * aux_loss
            + self.propagation_loss_weight * prop_loss
        )

        loss_dict["loss"] = total_loss

        return loss_dict
