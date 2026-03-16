"""Frame transform builders."""

from __future__ import annotations

from typing import Any


def build_frame_transform(config: dict[str, Any]):
    """Build a torchvision transform for raw frame loading."""

    from torchvision import transforms

    image_size = int(config.get("image_size", 224))
    mean = config.get("mean", [0.48145466, 0.4578275, 0.40821073])
    std = config.get("std", [0.26862954, 0.26130258, 0.27577711])
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
