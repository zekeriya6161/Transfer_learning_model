import argparse
import os

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.dataset import MaritimeDataset, build_transforms, collate_fn
from src.loss import DetectionLoss
from src.metrics import evaluate_metrics
from src.model import ResNetFPNDetector
from src.utils import load_checkpoint, load_config, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResNet18 + FPN Anchor-Free Dedektör Eğitimi")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--resume", type=str, default=None, help="Devam edilecek checkpoint yolu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Aktif cihaz: {device}")

    # 1. Veri Seti ve Yükleyiciler
    img_size = cfg["data"]["img_size"]
    train_ds = MaritimeDataset(
        images_dir=cfg["data"]["train_images"],
        labels_dir=cfg["data"]["train_labels"],
        transforms=build_transforms(img_size=img_size, is_train=True),
    )
    val_ds = MaritimeDataset(
        images_dir=cfg["data"]["val_images"],
        labels_dir=cfg["data"]["val_labels"],
        transforms=build_transforms(img_size=img_size, is_train=False),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )
    print(f"Eğitim: {len(train_ds)} resim ({len(train_loader)} batch) | Test/Val: {len(val_ds)} resim")

    # 2. Model, Kayıp ve Optimizasyon
    model = ResNetFPNDetector(
        num_classes=cfg["model"]["num_classes"],
        fpn_channels=cfg["model"]["fpn_channels"],
        dropout=cfg["model"]["dropout"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    criterion = DetectionLoss(
        lambda_box=cfg["loss"]["lambda_box"],
        lambda_obj=cfg["loss"]["lambda_obj"],
        lambda_cls=cfg["loss"]["lambda_cls"],
        focal_alpha=cfg["loss"]["focal_alpha"],
        focal_gamma=cfg["loss"]["focal_gamma"],
        label_smoothing=cfg["train"]["label_smoothing"],
        grid_size=cfg["train"]["grid_size"],
    )

    epochs = cfg["train"]["epochs"]
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["train"]["eta_min"])

    save_dir = cfg["train"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pth")
    last_ckpt_path = os.path.join(save_dir, "last_checkpoint.pth")

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume and os.path.exists(args.resume):
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = ckpt["epoch"]
        best_val_loss = ckpt["best_val_loss"]
        print(f"Checkpoint yüklendi: {args.resume} (Tur {start_epoch} sonrası devam ediliyor)")

    # 3. Eğitim Döngüsü
    for epoch in range(start_epoch, epochs):
        model.train()
        tr_stats = {"total": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0}

        for images, gt_boxes, gt_labels in train_loader:
            images = images.to(device)
            preds = model(images)
            loss, items = criterion(preds, gt_boxes, gt_labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["train"]["grad_clip"])
            optimizer.step()

            for k in tr_stats:
                tr_stats[k] += items[k]

        for k in tr_stats:
            tr_stats[k] /= len(train_loader)

        # Doğrulama
        model.eval()
        val_stats = {"total": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0}
        with torch.no_grad():
            for images, gt_boxes, gt_labels in val_loader:
                images = images.to(device)
                preds = model(images)
                _, items = criterion(preds, gt_boxes, gt_labels)
                for k in val_stats:
                    val_stats[k] += items[k]

        for k in val_stats:
            val_stats[k] /= len(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(
            f"\n{'=' * 75}\n"
            f"Tur [{epoch + 1:03d}/{epochs}] | LR: {current_lr:.6f}\n"
            f"  Train -> Top: {tr_stats['total']:.4f} (Kutu: {tr_stats['box']:.4f} | Güven: {tr_stats['obj']:.4f} | Sınıf: {tr_stats['cls']:.4f})\n"
            f"  Val   -> Top: {val_stats['total']:.4f} (Kutu: {val_stats['box']:.4f} | Güven: {val_stats['obj']:.4f} | Sınıf: {val_stats['cls']:.4f})"
        )

        if val_stats["total"] < best_val_loss:
            best_val_loss = val_stats["total"]
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Yeni en iyi model kaydedildi: {best_model_path} (Val Loss: {best_val_loss:.4f})")

        save_checkpoint(last_ckpt_path, epoch + 1, model, optimizer, scheduler, best_val_loss)

        if (epoch + 1) % cfg["train"]["eval_interval"] == 0 or (epoch + 1) == epochs:
            m = evaluate_metrics(
                model=model,
                dataloader=val_loader,
                device=device,
                img_size=img_size,
                conf_thresh=cfg["eval"]["conf_thresh"],
                nms_iou_thresh=cfg["eval"]["iou_thresh"],
                map_iou_thresh=cfg["eval"]["map_iou_thresh"],
            )
            print(
                f"  [METRİK] mAP@50: {m['mAP_50']:.4f} | mAP@50:95: {m['mAP_50_95']:.4f} | "
                f"P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1']:.4f}"
            )


if __name__ == "__main__":
    main()