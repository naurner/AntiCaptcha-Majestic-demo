import os
import cv2
import numpy as np


def normalize_images(input_dir, output_dir, num_images):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i in range(num_images):
        input_path = os.path.join(input_dir, f'{i+1}.png')
        output_path = os.path.join(output_dir, f'norm_{i+1}.png')

        if not os.path.exists(input_path):
            continue

        img = cv2.imread(input_path)
        if img is None:
            continue

        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized_img = cv2.resize(gray_img, (224, 224))
        normalized_img = cv2.normalize(resized_img, None, alpha=0, beta=255,
                                      norm_type=cv2.NORM_MINMAX)

        cv2.imwrite(output_path, normalized_img)

        if (i + 1) % 10 == 0:
            print(f"Обработано {i + 1}/{num_images}")

    print(f"Готово! Обработано {num_images} изображений")


