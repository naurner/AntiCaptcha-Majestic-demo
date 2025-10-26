# AntiCaptcha Classifier

Распознавание капчи. 4 класса: A, D, S, W.

## Запуск

```bash
pip install -r requirements.txt
python create_dataset.py
python main.py
python visualize.py
```

## Файлы

- `create_dataset.py` - создаёт dataset.json
- `main.py` - обучает модель
- `visualize.py` - показывает результаты

## Результат

После обучения:
- `captcha_model.h5` - модель
- `test_results.png` - предсказания
- `training_history.png` - графики

Точность ~95% за 5-7 эпох.


