import torch
import torch.nn as nn


class LocalizationLoss(nn.Module):

    def __init__(
        self,
        smooth_l1_weight=1.0,
        giou_weight=1.0,
        eps=1e-7
    ):

        super().__init__()

        self.smooth_l1 = nn.SmoothL1Loss()

        self.smooth_l1_weight = smooth_l1_weight
        self.giou_weight = giou_weight

        self.eps = eps

    def box_area(self, boxes):

        return (
            (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
            *
            (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        )

    def giou_loss(self, pred, target):

        # -------------------------
        # Intersection
        # -------------------------

        x1 = torch.max(pred[:, 0], target[:, 0])
        y1 = torch.max(pred[:, 1], target[:, 1])

        x2 = torch.min(pred[:, 2], target[:, 2])
        y2 = torch.min(pred[:, 3], target[:, 3])

        inter = (
            (x2 - x1).clamp(min=0)
            *
            (y2 - y1).clamp(min=0)
        )

        # -------------------------
        # Areas
        # -------------------------

        area_pred = self.box_area(pred)
        area_target = self.box_area(target)

        union = area_pred + area_target - inter

        iou = inter / (union + self.eps)

        # -------------------------
        # Smallest enclosing box
        # -------------------------

        cx1 = torch.min(pred[:, 0], target[:, 0])
        cy1 = torch.min(pred[:, 1], target[:, 1])

        cx2 = torch.max(pred[:, 2], target[:, 2])
        cy2 = torch.max(pred[:, 3], target[:, 3])

        c_area = (
            (cx2 - cx1).clamp(min=0)
            *
            (cy2 - cy1).clamp(min=0)
        )

        giou = iou - (
            (c_area - union)
            /
            (c_area + self.eps)
        )

        return (1 - giou).mean()

    def forward(
        self,
        pred,
        target
    ):

        smooth = self.smooth_l1(
            pred,
            target
        )

        giou = self.giou_loss(
            pred,
            target
        )

        loss = (

            self.smooth_l1_weight * smooth

            +

            self.giou_weight * giou

        )

        return loss