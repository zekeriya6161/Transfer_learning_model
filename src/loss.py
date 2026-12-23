from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.ops import complete_box_iou_loss, sigmoid_focal_loss


def build_targets(
    gt_boxes_tuple: Tuple[torch.Tensor, ...],
    gt_labels_tuple: Tuple[torch.Tensor, ...],
    batch_size: int,
    device: torch.device,
    grid_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_box = torch.zeros((batch_size, grid_size, grid_size, 4), dtype=torch.float32, device=device)
    target_obj = torch.zeros((batch_size, grid_size, grid_size, 1), dtype=torch.float32, device=device)
    target_cls = torch.zeros((batch_size, grid_size, grid_size), dtype=torch.long, device=device)

    for b in range(batch_size):
        boxes = gt_boxes_tuple[b]
        labels = gt_labels_tuple[b]

        for i, box in enumerate(boxes):
            xc, yc, w, h = box.tolist()
            if w <= 0.0 or h <= 0.0:
                continue

            x_scaled = xc * grid_size
            y_scaled = yc * grid_size
            w_scaled = w * grid_size
            h_scaled = h * grid_size

            gx = max(0, min(int(x_scaled), grid_size - 1))
            gy = max(0, min(int(y_scaled), grid_size - 1))

            x1 = x_scaled - (w_scaled / 2.0)
            y1 = y_scaled - (h_scaled / 2.0)
            x2 = x_scaled + (w_scaled / 2.0)
            y2 = y_scaled + (h_scaled / 2.0)

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = gx + dx, gy + dy
                    if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                        continue

                    cx, cy = nx + 0.5, ny + 0.5
                    inside_box = (x1 < cx < x2) and (y1 < cy < y2)

                    if (dx == 0 and dy == 0) or inside_box:
                        if target_obj[b, ny, nx, 0] == 0.0:
                            target_box[b, ny, nx, 0] = max(0.0, cx - x1)  # sol
                            target_box[b, ny, nx, 1] = max(0.0, cy - y1)  # ust
                            target_box[b, ny, nx, 2] = max(0.0, x2 - cx)  # sag
                            target_box[b, ny, nx, 3] = max(0.0, y2 - cy)  # alt

                            target_obj[b, ny, nx, 0] = 1.0
                            target_cls[b, ny, nx] = int(labels[i])

    return target_box, target_obj, target_cls



# !Ne olduğuna bak bunun 

class DetectionLoss(nn.Module):
    """CIoU (Kutu) + Sigmoid Focal (Güven) + Label-Smoothed CrossEntropy (Sınıf) kaybı."""

    def __init__(
        self,
        lambda_box: float = 7.5,
        lambda_obj: float = 2.5,
        lambda_cls: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        grid_size: int = 64,
    ) -> None:
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.grid_size = grid_size
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        preds: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gt_boxes_tuple: Tuple[torch.Tensor, ...],
        gt_labels_tuple: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        box_pred, obj_pred, cls_pred = preds
        device = box_pred.device
        batch_size = box_pred.size(0)

        target_box, target_obj, target_cls = build_targets(
            gt_boxes_tuple=gt_boxes_tuple,
            gt_labels_tuple=gt_labels_tuple,
            batch_size=batch_size,
            device=device,
            grid_size=self.grid_size,
        )

        pos_mask = (target_obj > 0).squeeze(-1)
        num_pos = target_obj.sum().clamp(min=1.0)

        loss_obj = (
            sigmoid_focal_loss(
                obj_pred,
                target_obj,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
                reduction="sum",
            )
            / num_pos
        )

        if pos_mask.any():
            pred_ltrb = box_pred[pos_mask]
            gt_ltrb = target_box[pos_mask]

            pred_xyxy = torch.cat([-pred_ltrb[:, :2], pred_ltrb[:, 2:]], dim=-1)
            gt_xyxy = torch.cat([-gt_ltrb[:, :2], gt_ltrb[:, 2:]], dim=-1)

            loss_box = complete_box_iou_loss(pred_xyxy, gt_xyxy, reduction="mean")
            loss_cls = self.ce_loss(cls_pred[pos_mask], target_cls[pos_mask])
        else:
            loss_box = torch.tensor(0.0, device=device)
            loss_cls = torch.tensor(0.0, device=device)

        total_loss = (
            (self.lambda_box * loss_box)
            + (self.lambda_obj * loss_obj)
            + (self.lambda_cls * loss_cls)
        )

        loss_items = {
            "total": total_loss.item(),
            "box": loss_box.item(),
            "obj": loss_obj.item(),
            "cls": loss_cls.item(),
        }
        return total_loss, loss_items