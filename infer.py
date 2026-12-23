import argparse
import os
from typing import List

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2

from src.metrics import decode_predictions
from src.model import ResNetFPNDetector
from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResNet18 + FPN Görsel Çıkarım (Inference)")
    parser.add_argument("--weights", type=str, required=True, help="Eğitilmiş .pth ağırlık dosyası")
    parser.add_argument("--source", type=str, required=True, help="Görüntü dosyası veya klasör yolu")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--conf", type=float, default=0.45, help="Güven eşiği")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU eşiği")
    parser.add_argument("--output", type=str, default="outputs", help="Çıktı klasörü")
    return parser.parse_args()


def collect_images(source: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png")
    if os.path.isfile(source):
        return [source]
    return sorted(
        os.path.join(source, f)
        for f in os.listdir(source)
        if f.lower().endswith(exts)
    )


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    img_size = cfg["data"]["img_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNetFPNDetector(
        num_classes=cfg["model"]["num_classes"],
        fpn_channels=cfg["model"]["fpn_channels"],
        dropout=0.0,
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    transform = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )

    os.makedirs(args.output, exist_ok=True)
    image_paths = collect_images(args.source)
    print(f"Toplam {len(image_paths)} görüntü işleniyor...")

    for path in image_paths:
        orig_bgr = cv2.imread(path)
        if orig_bgr is None:
            continue
        orig_h, orig_w = orig_bgr.shape[:2]
        rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

        tensor = transform(image=rgb)["image"].unsqueeze(0).to(device)
        box_p, obj_p, cls_p = model(tensor)
        pred = decode_predictions(
            box_p, obj_p, cls_p, img_size=img_size, conf_thresh=args.conf, iou_thresh=args.iou
        )[0]

        scale_x = orig_w / img_size
        scale_y = orig_h / img_size

        for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
            x1, y1, x2, y2 = box.cpu().tolist()
            x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
            y1, y2 = int(y1 * scale_y), int(y2 * scale_y)

            cv2.rectangle(orig_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"Class {label.item()} ({score.item():.2f})"
            cv2.putText(orig_bgr, text, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out_path = os.path.join(args.output, os.path.basename(path))
        cv2.imwrite(out_path, orig_bgr)

    print(f"Tamamlandı. Çıktılar '{args.output}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()