"""
Segmentation loss functions.

Implements various losses for semantic segmentation:
- Cross-Entropy Loss
- Dice Loss
- Focal Loss
- Combined losses
"""

from typing import Optional, Dict
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SegmentationLoss(nn.Module):
    """
    Combined segmentation loss with multiple components.

    Supports:
    - Cross-entropy (CE) loss
    - Dice loss (better for class imbalance)
    - Focal loss (handle hard examples)
    - Combined CE + Dice

    Example:
        >>> loss_fn = SegmentationLoss(
        ...     loss_type="ce_dice",
        ...     class_weights=torch.tensor([1.0, 2.0]),  # Weight hazard class more
        ...     dice_weight=0.5,
        ... )
        >>> logits = torch.rand(2, 2, 128, 128)
        >>> targets = torch.randint(0, 2, (2, 128, 128))
        >>> loss_dict = loss_fn(logits, targets)
        >>> total_loss = loss_dict['loss']
    """

    def __init__(
        self,
        loss_type: str = "ce_dice",
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
        dice_weight: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        """
        Initialize segmentation loss.

        Args:
            loss_type: Type of loss ("ce", "dice", "focal", "ce_dice")
            class_weights: Per-class weights [num_classes]
            ignore_index: Index to ignore in loss computation (e.g., for masked pixels)
            dice_weight: Weight for Dice loss in combined loss
            focal_alpha: Focal loss alpha parameter
            focal_gamma: Focal loss gamma parameter (focus on hard examples)
            label_smoothing: Label smoothing factor (0 = no smoothing)
        """
        super().__init__()

        self.loss_type = loss_type
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight

        # Cross-entropy loss
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )

        # Dice loss
        self.dice_loss = DiceLoss(ignore_index=ignore_index)

        # Focal loss
        self.focal_loss = FocalLoss(
            alpha=focal_alpha,
            gamma=focal_gamma,
            ignore_index=ignore_index,
        )

        logger.info(
            f"Initialized SegmentationLoss: type={loss_type}, "
            f"dice_weight={dice_weight}"
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute segmentation loss.

        Args:
            logits: Predicted logits [B, num_classes, H, W]
            targets: Ground truth labels [B, H, W]
            mask: Optional region mask [B, H, W] (True = valid, False = ignore)

        Returns:
            Dictionary with 'loss' and individual loss components
        """
        # Apply mask to targets if provided
        if mask is not None:
            targets = targets.clone()
            targets[~mask] = self.ignore_index

        # Compute losses based on type
        if self.loss_type == "ce":
            ce = self.ce_loss(logits, targets)
            return {"loss": ce, "ce_loss": ce}

        elif self.loss_type == "dice":
            dice = self.dice_loss(logits, targets)
            return {"loss": dice, "dice_loss": dice}

        elif self.loss_type == "focal":
            focal = self.focal_loss(logits, targets)
            return {"loss": focal, "focal_loss": focal}

        elif self.loss_type == "ce_dice":
            ce = self.ce_loss(logits, targets)
            dice = self.dice_loss(logits, targets)
            total = (1 - self.dice_weight) * ce + self.dice_weight * dice
            return {
                "loss": total,
                "ce_loss": ce,
                "dice_loss": dice,
            }

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.

    Particularly good for class-imbalanced problems like hazard detection
    where hazard areas are small compared to normal areas.

    Dice coefficient: 2 * |X ∩ Y| / (|X| + |Y|)
    Dice loss: 1 - Dice coefficient

    Example:
        >>> loss_fn = DiceLoss()
        >>> logits = torch.rand(2, 2, 128, 128)
        >>> targets = torch.randint(0, 2, (2, 128, 128))
        >>> loss = loss_fn(logits, targets)
    """

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_index: int = -1,
        apply_softmax: bool = True,
    ):
        """
        Initialize Dice loss.

        Args:
            smooth: Smoothing factor to avoid division by zero
            ignore_index: Index to ignore
            apply_softmax: Apply softmax to logits (True if raw logits)
        """
        super().__init__()

        self.smooth = smooth
        self.ignore_index = ignore_index
        self.apply_softmax = apply_softmax

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            logits: Predicted logits [B, num_classes, H, W]
            targets: Ground truth labels [B, H, W]

        Returns:
            Dice loss (scalar)
        """
        num_classes = logits.shape[1]

        # Convert logits to probabilities
        if self.apply_softmax:
            probs = F.softmax(logits, dim=1)
        else:
            probs = logits

        # One-hot encode targets
        targets_one_hot = F.one_hot(
            targets.clamp(min=0),  # Ignore negative indices for one-hot
            num_classes=num_classes
        ).permute(0, 3, 1, 2).float()  # [B, num_classes, H, W]

        # Mask out ignore_index
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).unsqueeze(1)  # [B, 1, H, W]
            probs = probs * mask
            targets_one_hot = targets_one_hot * mask

        # Compute Dice coefficient per class
        dice_scores = []
        for class_idx in range(num_classes):
            pred = probs[:, class_idx]
            target = targets_one_hot[:, class_idx]

            # Intersection and union
            intersection = (pred * target).sum()
            union = pred.sum() + target.sum()

            # Dice coefficient
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)

        # Average Dice across classes
        dice_loss = 1.0 - torch.stack(dice_scores).mean()

        return dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling hard examples.

    Focal loss reduces the loss contribution from easy examples and focuses
    on hard, misclassified examples.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Where:
    - p_t is the model's estimated probability for the true class
    - γ (gamma) controls how much to down-weight easy examples
    - α (alpha) is a class-balancing weight

    Example:
        >>> loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        >>> logits = torch.rand(2, 2, 128, 128)
        >>> targets = torch.randint(0, 2, (2, 128, 128))
        >>> loss = loss_fn(logits, targets)
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        ignore_index: int = -1,
    ):
        """
        Initialize Focal loss.

        Args:
            alpha: Weighting factor for class imbalance (typically 0.25)
            gamma: Focusing parameter (typically 2.0)
                Higher gamma → more focus on hard examples
            ignore_index: Index to ignore
        """
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Focal loss.

        Args:
            logits: Predicted logits [B, num_classes, H, W]
            targets: Ground truth labels [B, H, W]

        Returns:
            Focal loss (scalar)
        """
        # Compute cross-entropy
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            ignore_index=self.ignore_index,
        )  # [B, H, W]

        # Get predicted probabilities for true class
        probs = F.softmax(logits, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B, H, W]

        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma

        # Apply focal weight and alpha
        focal_loss = self.alpha * focal_weight * ce_loss

        # Mask out ignore_index and compute mean
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index)
            focal_loss = focal_loss[mask].mean()
        else:
            focal_loss = focal_loss.mean()

        return focal_loss
