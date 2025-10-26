import os
import json
import cv2
from sklearn.model_selection import train_test_split


def load_dataset(json_path='dataset.json'):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    image_paths = [item['path'] for item in data['train']]
    tags = [item['label'] for item in data['train']]

    return image_paths, tags


def load_images(image_paths):
    images_list = []

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is not None:
            images_list.append(img)

        if (i + 1) % 100 == 0:
            print(f"Загружено {i + 1}/{len(image_paths)}")

    print(f"Загружено {len(images_list)} изображений")
    return images_list


def split_dataset(images, tags, test_size=0.2, random_state=42):
    return train_test_split(images, tags, test_size=test_size, random_state=random_state)

