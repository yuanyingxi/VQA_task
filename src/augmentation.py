"""
Data augmentation & image enhancement for VizWiz-VQA.

Per-image augmentations:
    classical:   random_crop, random_rotation, brightness, gaussian_blur,
                 cutout, augmix
    enhancement: sharpen, clahe, autocontrast, zoom_in_crop, center_crop, trivial_augment

Batch-level augmentations:
    mixup, cutmix

Hyperparameter choices are based on VizWiz-QualityIssues statistics:
    ~9% images have rotation issues, ~41% blur,
    significant bright, dark, framing, obstruction proportions
Reference: Gurari et al., "Assessing Image Quality Issues for Real-World Problems", 2020
"""

import logging

import cv2
import numpy as np
import PIL.Image
import PIL.ImageFilter
import torch.nn as nn
import torchvision.transforms as T
from torchvision.transforms import v2

logger = logging.getLogger(__name__)

_NORMALIZE = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# ===========================================================================
#  Custom transforms for image enhancement
# ===========================================================================

class _Sharpen(nn.Module):
    """Unsharp mask sharpening via PIL."""
    def __init__(self, radius: int = 2, percent: int = 150) -> None:
        super().__init__()
        self.radius = radius
        self.percent = percent
    def forward(self, img: PIL.Image.Image) -> PIL.Image.Image:
        return img.filter(PIL.ImageFilter.UnsharpMask(radius=self.radius, percent=self.percent))
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(radius={self.radius}, percent={self.percent})"


class _CLAHE(nn.Module):
    """CLAHE on LAB L-channel via OpenCV."""
    def __init__(self, clip_limit: float = 2.0, grid_size: tuple = (8, 8)) -> None:
        super().__init__()
        self.clip_limit = clip_limit
        self.grid_size = grid_size
    def forward(self, img: PIL.Image.Image) -> PIL.Image.Image:
        img_np = np.array(img, dtype=np.uint8)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.grid_size)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return PIL.Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(clip_limit={self.clip_limit}, grid_size={self.grid_size})"


# ===========================================================================
#  Per-image augmentations
# ===========================================================================

def build_train_transform(augmentation: str | None = None) -> T.Compose:
    """
    Build training transform with a single augmentation.

    PIL-level augs go before ToTensor; RandomErasing (tensor-level) goes
    after Normalize.

    Args:
        augmentation: one of
            -- classical --
            "random_crop", "random_rotation", "brightness",
            "gaussian_blur", "cutout", "augmix",
            "mixup", "cutmix" (handled at batch level, no per-image change),
            -- enhancement (information-preserving, single only) --
            "sharpen", "clahe", "autocontrast",
            "zoom_in_crop", "center_crop",
            "trivial_augment",
            or None for baseline.
    """
    augs: list = []

    # ---------- PIL-level augmentation ----------
    if augmentation == "random_crop":
        # VizWiz has framing issues; conservative crop forces model to not
        # rely on local features. ratio=(0.75, 1.33) allows non-square crops.
        scale = (0.9, 1.0)
        ratio = (0.75, 1.33)
        augs.append(T.RandomResizedCrop(224, scale=scale, ratio=ratio))
        logger.info(f"Augmentation params: random_crop | scale={scale} ratio={ratio}")
    elif augmentation == "zoom_in_crop":
        # Conservative zoom: keep >=85% of the image, near-square ratio.
        # Designed for VizWiz where the subject is often small.
        scale = (0.85, 1.0)
        ratio = (0.9, 1.1)
        augs.append(T.RandomResizedCrop(224, scale=scale, ratio=ratio))
        logger.info(f"Augmentation params: zoom_in_crop | scale={scale} ratio={ratio}")
    elif augmentation == "center_crop":
        # Slight upscale → CenterCrop: preserves center bias common in BLV photography.
        resize = 240
        centreCrop = 224
        augs.append(T.Resize(resize))
        augs.append(T.CenterCrop(centreCrop))
        logger.info(f"Augmentation params: center_crop | resize={resize} crop={centreCrop}")
    else:
        _post_resize = None  # aug that must go AFTER Resize

        if augmentation == "sharpen":
            radius = 2
            percent = 150
            augs.append(_Sharpen(radius=radius, percent=percent))
            logger.info(f"Augmentation params: sharpen | radius={radius} percent={percent}")
        elif augmentation == "clahe":
            clip_limit = 2.0
            grid_size = (8, 8)
            augs.append(_CLAHE(clip_limit=clip_limit, grid_size=grid_size))
            logger.info(f"Augmentation params: clahe | clip_limit={clip_limit} grid={grid_size}")
        elif augmentation == "trivial_augment":
            _post_resize = T.TrivialAugmentWide()
            logger.info("Augmentation params: trivial_augment | TrivialAugmentWide")
        elif augmentation == "autocontrast":
            # Global contrast stretch, complementary to CLAHE (local).
            # Retained here for ablation: local vs global contrast enhancement.
            p = 1.0
            _post_resize = T.RandomAutocontrast(p=p)
            logger.info(f"Augmentation params: autocontrast | RandomAutocontrast(p={p})")
        elif augmentation == "random_rotation":
            # Mild rotation augmentation for camera tilt robustness.
            # Large rotations would distort text, harming OCR-heavy VizWiz questions.
            degrees = 10
            augs.append(T.RandomRotation(degrees=degrees, fill=0))
            logger.info(f"Augmentation params: random_rotation | degrees=±{degrees}")
        elif augmentation == "brightness":
            # VizWiz has both overexposed and underexposed images.
            # Only brightness jittered; hue/saturation preserved for color QA.
            # Mild range: 70%-130% to avoid destroying already
            # under-/over-exposed VizWiz samples.
            brightness = (0.7, 1.3)
            augs.append(T.ColorJitter(brightness=brightness))
            logger.info(f"Augmentation params: brightness | range={brightness}")
        elif augmentation == "gaussian_blur":
            # VizWiz images are naturally blurry; this simulates motion blur
            # and out-of-focus shots common in blind photography.
            kernel_size = 5
            sigma = (0.1, 2.0)
            p = 0.5
            augs.append(T.RandomApply([T.GaussianBlur(kernel_size=kernel_size, sigma=sigma)],p=p))
            # augs.append(T.GaussianBlur(kernel_size=kernel_size, sigma=sigma))
            logger.info(f"Augmentation params: gaussian_blur | kernel={kernel_size} sigma={sigma} p={p}")
        elif augmentation == "augmix":
            severity = 3
            mixture_width = 3
            alpha = 1.0
            augs.append(T.AugMix(severity=severity, mixture_width=mixture_width, alpha=alpha))
            logger.info(f"Augmentation params: augmix | severity={severity} width={mixture_width} alpha={alpha}")
        # cutout handled after ToTensor (tensor-level); mixup/cutmix in training loop

        augs.append(T.Resize((224, 224)))
        if _post_resize is not None:
            augs.append(_post_resize)

    augs.append(T.ToTensor())
    augs.append(_NORMALIZE)

    # ---------- Tensor-level augmentation ----------
    if augmentation == "cutout":
        # scale=(0.02, 0.07): erase 2%-7% of image area.
        # value=0 fills erased regions with normalized value 0,
        # corresponding approximately to ImageNet mean color.
        p = 1.0
        erase_scale = (0.02, 0.07)
        erase_ratio = (0.3, 3.3)
        value = 0.0
        augs.append(
            T.RandomErasing(p=p, scale=erase_scale, ratio=erase_ratio, value=value)
        )
        logger.info(f"Augmentation params: cutout | scale={erase_scale} ratio={erase_ratio} p={p}")

    return T.Compose(augs)


def build_val_transform() -> T.Compose:
    """
    Validation transform (no augmentation, deterministic).
    """
    return T.Compose(
        [T.Resize((224, 224)), T.ToTensor(), _NORMALIZE]
    )


# ===========================================================================
#  Batch-level augmentations
# ===========================================================================

def get_batch_aug_fn(aug_name: str | None, num_classes: int = 1003):
    """
    Return a batch-level augmentation transform (v2.MixUp / v2.CutMix) or None.

    Batch-level augs operate AFTER the DataLoader collates a batch:
        mixed_images, soft_labels = fn(images, hard_labels)
    where soft_labels is a (B, num_classes) float tensor (one-hot mixed).
    CrossEntropyLoss accepts this directly — no custom criterion needed.

    Args:
        aug_name:    "mixup", "cutmix", or None.
        num_classes: number of answer classes (for one-hot encoding).
    """
    if aug_name == "mixup":
        alpha = 0.2
        logger.info(f"Augmentation params: mixup | alpha={alpha}")
        return v2.MixUp(alpha=alpha, num_classes=num_classes)
    if aug_name == "cutmix":
        alpha = 1.0
        logger.info(f"Augmentation params: cutmix | alpha={alpha}")
        return v2.CutMix(alpha=alpha, num_classes=num_classes)
    return None
