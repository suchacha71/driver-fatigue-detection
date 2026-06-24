import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_train_transform(image_size: int):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.04, scale_limit=0.08, rotate_limit=12, p=0.5),
            A.RandomBrightnessContrast(p=0.35),
            A.MotionBlur(blur_limit=3, p=0.15),
            A.CoarseDropout(max_holes=2, max_height=32, max_width=32, p=0.2),
            A.Normalize(),
            ToTensorV2(),
        ]
    )


def build_eval_transform(image_size: int):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(),
            ToTensorV2(),
        ]
    )

