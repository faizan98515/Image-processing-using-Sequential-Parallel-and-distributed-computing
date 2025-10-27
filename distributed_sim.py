import os
import cv2
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Process, Manager, cpu_count


# CONFIGURATION
INPUT_DIR = "images_dataset"
OUTPUT_DIR = "sample_output/output_distributed"
RESIZE_SHAPE = (128, 128)
WATERMARK_TEXT = "PDC LAB"
FONT_PATH = None 
NUM_NODES = 2     # Simulate 2 nodes
SEQUENTIAL_TIME = 0.23


# WATERMARK FUNCTION
def add_watermark(image_pil, text, font_path=None):
    """Add watermark with Pillow (handles both old/new Pillow versions)."""
    draw = ImageDraw.Draw(image_pil)
    if font_path and os.path.exists(font_path):
        font = ImageFont.truetype(font_path, 14)
    else:
        font = ImageFont.load_default()

    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
    except AttributeError:
        text_w, text_h = draw.textsize(text, font=font)

    x, y = image_pil.width - text_w - 8, image_pil.height - text_h - 8
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    return image_pil


# IMAGE PROCESSING FUNCTION
def process_images(node_id, task_list, return_dict):
    """Simulated node that processes a subset of images."""
    start_time = time.time()
    count = 0

    for img_path, output_path in task_list:
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Resize
            img_resized = cv2.resize(img, RESIZE_SHAPE)

            # Watermark
            img_pil = Image.fromarray(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
            img_pil = add_watermark(img_pil, WATERMARK_TEXT, FONT_PATH)
            final_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

            # Save
            cv2.imwrite(output_path, final_img)
            count += 1
        except Exception as e:
            print(f"Node {node_id} error processing {img_path}: {e}")

    end_time = time.time()
    duration = end_time - start_time
    return_dict[node_id] = (count, duration)


# MAIN DISTRIBUTED FUNCTION
def distributed_processing():
    """Simulate distributed task execution across 2 logical nodes."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Collect all image paths
    tasks = []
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

    # Divide tasks equally between 2 nodes
    mid = len(tasks) // NUM_NODES
    node_tasks = [tasks[:mid], tasks[mid:]]

    # Shared dictionary for results
    with Manager() as manager:
        return_dict = manager.dict()

        # Create node processes
        processes = []
        for i in range(NUM_NODES):
            p = Process(target=process_images, args=(i + 1, node_tasks[i], return_dict))
            processes.append(p)

        total_start = time.time()

        # Start all nodes
        for p in processes:
            p.start()

        # Wait for all nodes to finish
        for p in processes:
            p.join()

        total_end = time.time()
        total_time = total_end - total_start

        # Display individual node stats
        total_images = 0
        for node_id, (count, duration) in return_dict.items():
            print(f"Node {node_id} processed {count} images in {duration:.2f}s")
            total_images += count

        # Calculate efficiency
        efficiency = SEQUENTIAL_TIME / total_time

        print(f"Total distributed time: {total_time:.2f}s")
        print(f"Efficiency: {efficiency:.2f}x over sequential")


if __name__ == "__main__":
    distributed_processing()
