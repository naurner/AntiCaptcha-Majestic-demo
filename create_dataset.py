import os
import json

train_norm_dir = 'train_norm'
test_norm_dir = 'test_norm'

dataset = {
    'train': [],
    'test': [],
    'classes': ['A', 'D', 'S', 'W'],
    'class_mapping': {0: 'A', 1: 'D', 2: 'S', 3: 'W'}
}

if os.path.exists(train_norm_dir):
    for filename in sorted(os.listdir(train_norm_dir)):
        if filename.endswith('.png'):
            num = int(filename.replace('norm_', '').replace('.png', ''))
            if num <= 200:
                label = 0
            elif num <= 400:
                label = 1
            elif num <= 600:
                label = 2
            else:
                label = 3

            dataset['train'].append({
                'path': os.path.join(train_norm_dir, filename),
                'label': label,
                'class': dataset['class_mapping'][label]
            })

if os.path.exists(test_norm_dir):
    for filename in sorted(os.listdir(test_norm_dir)):
        if filename.endswith('.png'):
            num = int(filename.replace('norm_', '').replace('.png', ''))
            if num <= 35:
                label = 0
            elif num <= 70:
                label = 1
            elif num <= 105:
                label = 2
            else:
                label = 3

            dataset['test'].append({
                'path': os.path.join(test_norm_dir, filename),
                'label': label,
                'class': dataset['class_mapping'][label]
            })

with open('dataset.json', 'w', encoding='utf-8') as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"Train: {len(dataset['train'])}")
print(f"Test: {len(dataset['test'])}")
print("Сохранено в dataset.json")


