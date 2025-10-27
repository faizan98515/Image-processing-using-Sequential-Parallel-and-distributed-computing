import os
import cv2
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# CONFIGURATION
INPUT_DIR = "images_dataset"   # Input dataset folder
OUTPUT_DIR = "sample_output/output_seq"      # Output folder
WATERMARK_TEXT = "Faizan's PDC LAB"     # Watermark text
RESIZE_SHAPE = (128, 128)      # Resize dimensions (width, height)
FONT_PATH = None              


# MAIN PROCESS
def add_watermark(image_pil, text, font_path=None):
    """Add a simple white watermark at the bottom-right corner."""
    draw = ImageDraw.Draw(image_pil)
    if font_path and os.path.exists(font_path):
        font = ImageFont.truetype(font_path, 14)
    else:
        font = ImageFont.load_default()

    #Compatible with both old and new Pillow versions
    try:
        # New Pillow versions (>=10)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
    except AttributeError:
        # Older Pillow versions
        text_w, text_h = draw.textsize(text, font=font)

    x, y = image_pil.width - text_w - 8, image_pil.height - text_h - 8
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    return image_pil



def sequential_preprocess():
    """Perform sequential image resizing and watermarking."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    start_time = time.time()

    # Loop through all class folders
    for class_name in os.listdir(INPUT_DIR):
        class_path = os.path.join(INPUT_DIR, class_name)
        if not os.path.isdir(class_path):
            continue

        # Create corresponding output folder
        output_class_path = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(output_class_path, exist_ok=True)

        # Loop through all images
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)

            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Skipping invalid image: {img_path}")
                    continue

                # Resize
                img_resized = cv2.resize(img, RESIZE_SHAPE)

                # Convert to PIL (for watermark)
                img_pil = Image.fromarray(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
                img_pil = add_watermark(img_pil, WATERMARK_TEXT, FONT_PATH)

                # Convert back to OpenCV format
                final_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

                # Save processed image
                output_path = os.path.join(output_class_path, img_name)
                cv2.imwrite(output_path, final_img)

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    end_time = time.time()
    print(f"Sequential Processing Time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    sequential_preprocess()
