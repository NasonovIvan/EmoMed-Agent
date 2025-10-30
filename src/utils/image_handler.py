import base64
from io import BytesIO

from PIL import Image


def pil_image_to_base64(image: Image.Image, format="JPEG"):
    """Converts a PIL Image to a base64 string."""
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    buffered = BytesIO()
    image.save(buffered, format=format)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str
