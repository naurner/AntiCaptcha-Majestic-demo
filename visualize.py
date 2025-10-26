import os
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow import keras


def load_test():
    with open('dataset.json') as f:
        data = json.load(f)

    images, labels, paths = [], [], []
    for item in data['test'][:20]:
        img = cv2.imread(item['path'])
        if img is not None:
            images.append(img)
            labels.append(item['label'])
            paths.append(item['path'])

    return images, labels, paths, data['class_mapping']


def show_predictions(model, images, labels, paths, classes):
    X = np.array(images).reshape(-1, 224, 224, 3).astype('float32') / 255.0
    preds = model.predict(X)
    pred_labels = np.argmax(preds, axis=1)

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle('Тест', fontsize=16)

    for i, ax in enumerate(axes.flat):
        if i >= len(images):
            break

        img = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
        ax.imshow(img)

        true_class = classes[str(labels[i])]
        pred_class = classes[str(pred_labels[i])]
        conf = preds[i][pred_labels[i]] * 100

        color = 'green' if labels[i] == pred_labels[i] else 'red'
        ax.set_title(f"{true_class} → {pred_class} ({conf:.0f}%)", color=color)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('test_results.png', dpi=150)
    plt.show()

    correct = sum(1 for i in range(len(labels)) if labels[i] == pred_labels[i])
    print(f"Точность: {correct}/{len(labels)} ({correct/len(labels)*100:.0f}%)")


def show_history():
    if not os.path.exists('training_history.json'):
        return

    with open('training_history.json') as f:
        h = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(h['accuracy'], 'o-', label='Train')
    ax1.plot(h['val_accuracy'], 's-', label='Val')
    ax1.set_title('Accuracy')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(h['loss'], 'o-', label='Train')
    ax2.plot(h['val_loss'], 's-', label='Val')
    ax2.set_title('Loss')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()


def main():
    if not os.path.exists('captcha_model.h5'):
        print("Модель не найдена! Запустите main.py")
        return

    model = keras.models.load_model('captcha_model.h5')
    images, labels, paths, classes = load_test()

    show_predictions(model, images, labels, paths, classes)
    show_history()


if __name__ == "__main__":
    main()

