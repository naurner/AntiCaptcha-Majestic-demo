# AntiCaptcha Classifier

CNN-based image classifier that recognizes CAPTCHA types across 4 classes (A, D, S, W). Built as a demo for automated CAPTCHA bypass pipelines.

## How It Works

1. `create_dataset.py` — builds a labeled dataset from raw images
2. `main.py` — trains the CNN model and saves weights
3. `visualize.py` — plots training curves and confusion matrix

## Stack

`Python` `TensorFlow / Keras` `NumPy` `Matplotlib` `scikit-learn`

## Quick Start

```bash
git clone https://github.com/naurner/AntiCaptcha-Majestic-demo
cd AntiCaptcha-Majestic-demo
pip install -r requirements.txt

python create_dataset.py   # prepare data
python main.py             # train model
python visualize.py        # inspect results
```

## Classes

| Label | Description |
|-------|-------------|
| A     | Type A CAPTCHA |
| D     | Type D CAPTCHA |
| S     | Type S CAPTCHA |
| W     | Type W CAPTCHA |

