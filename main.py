import os
from src.data_loader import load_dataset, load_images, split_dataset
from src.model import create_model, prepare_data, train_model, evaluate_model


def main():
    if not os.path.exists('dataset.json'):
        print("dataset.json не найден! Запустите: python create_dataset.py")
        return

    print("Загрузка...")
    image_paths, tags = load_dataset()
    images = load_images(image_paths)

    X_train, X_test, y_train, y_test = split_dataset(images, tags)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    X_train_prep, y_train_prep = prepare_data(X_train, y_train)
    X_test_prep, y_test_prep = prepare_data(X_test, y_test)

    print("\nОбучение...")
    model = create_model()
    history = train_model(model, X_train_prep, y_train_prep, epochs=20)

    print("\nТест...")
    test_loss, test_acc = evaluate_model(model, X_test_prep, y_test_prep)

    best_val_acc = max(history.history['val_accuracy'])

    import json
    should_save = True
    saved_model_info = {
        'val_accuracy': best_val_acc,
        'test_accuracy': test_acc,
        'test_loss': test_loss
    }

    if os.path.exists('best_model_info.json'):
        with open('best_model_info.json', 'r') as f:
            old_info = json.load(f)
            old_val_acc = old_info['val_accuracy']
            old_test_acc = old_info['test_accuracy']

            if best_val_acc > old_val_acc:
                print(f"\n✓ Новая модель лучше!")
                print(f"  Val accuracy: {old_val_acc:.2%} → {best_val_acc:.2%}")
                print(f"  Test accuracy: {old_test_acc:.2%} → {test_acc:.2%}")
            else:
                print(f"\n✗ Новая модель хуже")
                print(f"  Val accuracy: {old_val_acc:.2%} (старая) vs {best_val_acc:.2%} (новая)")
                print(f"  Test accuracy: {old_test_acc:.2%} (старая) vs {test_acc:.2%} (новая)")
                should_save = False
    else:
        print(f"\n✓ Первая модель")

    if should_save:
        model.save('captcha_model.h5')
        with open('best_model_info.json', 'w') as f:
            json.dump(saved_model_info, f, indent=2)
        print("Модель и метрики сохранены")
    else:
        print("Модель не сохранена (старая лучше)")

    print(f"\nЭта прогонка: val={best_val_acc:.2%}, test={test_acc:.2%}")
    print("Запустите visualize.py")


if __name__ == "__main__":
    main()

