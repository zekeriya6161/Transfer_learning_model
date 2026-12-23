from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import batched_nms, box_iou


def decode_predictions(
    box_pred: torch.Tensor,
    obj_pred: torch.Tensor,
    cls_pred: torch.Tensor,
    img_size: int = 512,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> List[Dict[str, torch.Tensor]]:
    """Model çıktısını (ltrb, obj, cls) piksel koordinatlı xyxy kutularına ve NMS'e dönüştürür."""
    B, H, W, _ = box_pred.shape
    stride = img_size / H
    device = box_pred.device

    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )

    obj_prob = torch.sigmoid(obj_pred).squeeze(-1)
    cls_prob, cls_id = torch.softmax(cls_pred, dim=-1).max(dim=-1)
    final_score = obj_prob * cls_prob

    results: List[Dict[str, torch.Tensor]] = []
    for b in range(B):
        mask = final_score[b] > conf_thresh
        if not mask.any():
            results.append(
                {
                    "boxes": torch.zeros((0, 4), device=device),
                    "scores": torch.zeros((0,), device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                }
            )
            continue

        ltrb = box_pred[b][mask]
        cx = grid_x[mask]
        cy = grid_y[mask]

        x1 = ((cx - ltrb[:, 0]) * stride).clamp(0, img_size)
        y1 = ((cy - ltrb[:, 1]) * stride).clamp(0, img_size)
        x2 = ((cx + ltrb[:, 2]) * stride).clamp(0, img_size)
        y2 = ((cy + ltrb[:, 3]) * stride).clamp(0, img_size)

        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        scores = final_score[b][mask]
        labels = cls_id[b][mask]

        keep = batched_nms(boxes, scores, labels, iou_thresh)
        results.append(
            {
                "boxes": boxes[keep],
                "scores": scores[keep],
                "labels": labels[keep],
            }
        )

    return results


@torch.no_grad()
def evaluate_metrics(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    img_size: int = 512,
    conf_thresh: float = 0.25,
    nms_iou_thresh: float = 0.45,
    map_iou_thresh: float = 0.50,
) -> Dict[str, float]:
    """mAP@50, mAP@50:95, Precision, Recall ve F1 metriklerini hesaplar."""
    model.eval()
    map_metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox").to(device)

    tp_total, fp_total, fn_total = 0, 0, 0

    for images, gt_boxes_tuple, gt_labels_tuple in dataloader:
        images = images.to(device)
        box_p, obj_p, cls_p = model(images)

        preds = decode_predictions(
            box_p, obj_p, cls_p, img_size=img_size, conf_thresh=conf_thresh, iou_thresh=nms_iou_thresh
        )

        targets = []
        for b in range(images.size(0)):
            gt_box = gt_boxes_tuple[b].to(device)
            gt_label = gt_labels_tuple[b].to(device)

            if len(gt_box) > 0:
                xc, yc, w, h = gt_box[:, 0], gt_box[:, 1], gt_box[:, 2], gt_box[:, 3]
                gt_xyxy = torch.stack(
                    [
                        (xc - w / 2.0) * img_size,
                        (yc - h / 2.0) * img_size,
                        (xc + w / 2.0) * img_size,
                        (yc + h / 2.0) * img_size,
                    ],
                    dim=-1,
                )
            else:
                gt_xyxy = torch.zeros((0, 4), device=device)

            targets.append({"boxes": gt_xyxy, "labels": gt_label})

            p_boxes = preds[b]["boxes"]
            p_labels = preds[b]["labels"]

            if len(p_boxes) == 0:
                fn_total += len(gt_xyxy)
                continue
            if len(gt_xyxy) == 0:
                fp_total += len(p_boxes)
                continue

            iou_matrix = box_iou(p_boxes, gt_xyxy)
            matched_gt = set()

            for p_idx in range(len(p_boxes)):
                best_iou, gt_idx = iou_matrix[p_idx].max(dim=0)
                gt_idx_val = gt_idx.item()
                if (
                    best_iou.item() >= map_iou_thresh
                    and p_labels[p_idx] == gt_label[gt_idx_val]
                    and gt_idx_val not in matched_gt
                ):
                    tp_total += 1
                    matched_gt.add(gt_idx_val)
                else:
                    fp_total += 1

            fn_total += len(gt_xyxy) - len(matched_gt)

        map_metric.update(preds, targets)

    map_result = map_metric.compute()
    precision = tp_total / (tp_total + fp_total + 1e-6)
    recall = tp_total / (tp_total + fn_total + 1e-6)
    f1 = 2.0 * (precision * recall) / (precision + recall + 1e-6)

    return {
        "mAP_50": map_result["map_50"].item(),
        "mAP_50_95": map_result["map"].item(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }