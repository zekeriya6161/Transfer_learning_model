Python
import os
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def build_transforms(img_size: int = 512, is_train: bool = True) -> A.Compose:
    """Eğitim ve doğrulama için Albumentations dönüşüm hattı oluşturur."""
    bbox_params = A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_area=100,
        min_visibility=0.2,
    )

    if is_train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.MotionBlur(p=0.3),
                A.GaussianBlur(p=0.3),
                A.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1, p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
                ToTensorV2(),
            ],
            bbox_params=bbox_params,
        )

    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
            ToTensorV2(),
        ],
        bbox_params=bbox_params,
    )



class MaritimeDataset(Dataset):
    VALID_EXTX=(".jpg",".jpeg",".png")

    def __init__(self,images_dir:str,labels_dir:str,transforms:Optional[A.Compose]=None)->None:
        self.images_dir=images_dir
        self.labels_dir=labels_dir
        self.transforms=transforms
        self.image_files=sorted(
            f for f in os.listdir(images_dir) if f.lower().endswith(self.VALID_EXTX) 
        )
    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_name = self.image_files[index]
        image_path = os.path.join(self.images_dir, image_name)
        label_name = os.path.splitext(image_name)[0] + ".txt"
        label_path = os.path.join(self.labels_dir, label_name)

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes: List[List[float]] = []
        labels: List[int] = []

        if os.path.exists(label_path):
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])

                 
                    x_min = max(0.0, min(1.0, xc - w / 2.0))
                    y_min = max(0.0, min(1.0, yc - h / 2.0))
                    x_max = max(0.0, min(1.0, xc + w / 2.0))
                    y_max = max(0.0, min(1.0, yc + h / 2.0))

                    new_w = x_max - x_min
                    new_h = y_max - y_min
                    if new_w > 0.001 and new_h > 0.001:
                        boxes.append([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0, new_w, new_h])
                        labels.append(cls_id)

        if self.transforms is not None:
            transformed = self.transforms(image=image, bboxes=boxes, class_labels=labels)
            image = transformed["image"]
            boxes = list(transformed["bboxes"])
            labels = list(transformed["class_labels"])

        labels_tensor = torch.tensor(labels, dtype=torch.long)
        boxes_tensor = (
            torch.tensor(boxes, dtype=torch.float32)
            if len(boxes) > 0
            else torch.zeros((0, 4), dtype=torch.float32)
        )

        return image, boxes_tensor, labels_tensor






def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    images = torch.stack([item[0] for item in batch])
    boxes = tuple(item[1] for item in batch)
    labels = tuple(item[2] for item in batch)
    return images, boxes, labels

        