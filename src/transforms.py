import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms


def adjust_contrast(image: Image.Image) -> Image.Image:
    return Image.blend(image, ImageOps.autocontrast(image), alpha=0.5)


def resize_with_padding(image: Image.Image, size: int = 224) -> Image.Image:
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))
    background = int(np.median(border))
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=background)


def random_quarter_turn(image: Image.Image) -> Image.Image:
    return image.rotate(90 * torch.randint(4, ()).item(), expand=True)


def get_transforms(use_contrast: bool = False, augment: bool = False):
    steps = [transforms.Grayscale()]
    if use_contrast:
        steps.append(adjust_contrast)
    if augment:
        steps.extend([random_quarter_turn, transforms.ColorJitter(brightness=0.05)])

    return transforms.Compose([
        *steps,
        resize_with_padding,
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
