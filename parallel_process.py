import os
import cv2
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ProcessPoolExecutor, as_completed


# CONFIGURATION
INPUT_DIR = "images_dataset"
OUTPUT_DIR = "sample_output/output_parallel"
RESIZE_SHAPE = (128, 128)
WATERMARK_TEXT = "Faizan's PDC LAB"
FONT_PATH = None 
WORKERS = [1, 2, 4, 8]  # Configurations to test


# WATERMARK FUNCTION
def add_watermark(image_pil, text, font_path=None):
    draw = ImageDraw.Draw(image_pil)
    if font_path and os.path.exists(font_path):
        font = ImageFont.truetype(font_path, 14)
    else:
        font = ImageFont.load_default()

    # Support for both old and new Pillow versions
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
    except AttributeError:
        text_w, text_h = draw.textsize(text, font=font)

    x, y = image_pil.width - text_w - 8, image_pil.height - text_h - 8
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    return image_pil


# IMAGE PROCESSING FUNCTION
def process_image(task):
    img_path, output_path = task
    try:
        img = cv2.imread(img_path)
        if img is None:
            return f"Skipping invalid image: {img_path}"

        # Resize
        img_resized = cv2.resize(img, RESIZE_SHAPE)

        # Add watermark
        img_pil = Image.fromarray(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
        img_pil = add_watermark(img_pil, WATERMARK_TEXT, FONT_PATH)
        final_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # Save output
        cv2.imwrite(output_path, final_img)
        return None
    except Exception as e:
        return f"Error processing {img_path}: {e}"


# MAIN PARALLEL FUNCTION
def parallel_preprocess(num_workers):
    """Run image preprocessing using multiple workers."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    tasks = []

    # Prepare task list
    for class_name in os.listdir(INPUT_DIR):
        class_path = os.path.join(INPUT_DIR, class_name)
        if not os.path.isdir(class_path):
            continue

        output_class_path = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(output_class_path, exist_ok=True)

        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            output_path = os.path.join(output_class_path, img_name)
            tasks.append((img_path, output_path))

    start_time = time.time()

    # Run tasks in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_image, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            if result:
                print(result)

    end_time = time.time()
    return end_time - start_time


# ENTRY POINT
if __name__ == "__main__":
    print("Starting Parallel Processing...\n")
    base_time = None
    results = []

    for workers in WORKERS:
        print(f"Running with {workers} workers...")
        exec_time = parallel_preprocess(workers)
        if base_time is None:
            base_time = exec_time
        speedup = base_time / exec_time
        results.append((workers, exec_time, speedup))
        print(f"Time with {workers} workers: {exec_time:.2f} seconds\n")


    # PRINT SPEEDUP TABLE
    print("\nWorkers | Time (s) | Speedup")
    print("--------|----------|--------")
    for w, t, s in results:
        print(f"{w:<8}| {t:<8.2f}| {s:.2f}x")


