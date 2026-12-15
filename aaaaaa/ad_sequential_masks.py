"""Keep detector masks in the current whole-image pass coordinate system."""
from PIL import Image


def align_sequential_mask(mask: Image.Image, image: Image.Image, *,
                          detection_size: tuple[int, int], previous_pass: bool,
                          only_masked: bool, resize_mode: int) -> Image.Image:
    """Map the original detector mask directly onto a resized full canvas.

    ADetailer uses resize_mode=0 (stretch to the requested dimensions). Its
    next pass receives the previous processed image, but detector masks are
    still in the original canvas coordinates. Do not accumulate resampling or
    modify the source masks. Crop-only and unchanged-size paths are untouched.
    """
    if (not previous_pass or only_masked or resize_mode != 0
            or mask.size != detection_size or mask.size == image.size):
        return mask
    return mask.resize(image.size, resample=Image.Resampling.NEAREST)
