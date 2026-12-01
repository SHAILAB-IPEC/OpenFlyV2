"""The same fixed RGB image size used by OpenFLY supervised training."""
from PIL import Image


POLICY_IMAGE_SIZE = (896, 896)


def load_policy_image(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        if rgb.size != POLICY_IMAGE_SIZE:
            # qwen_vl_utils.fetch_image uses PIL's RGB default (bicubic) for
            # SFT's explicit resized_width/resized_height. Keep that behavior
            # for current observations, prompt history, and MAM anchors.
            rgb = rgb.resize(POLICY_IMAGE_SIZE, resample=Image.Resampling.BICUBIC)
        return rgb.copy()
