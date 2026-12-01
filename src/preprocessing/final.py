"""Two frozen shared handcrafted preprocessing recipes."""
import json
from pathlib import Path
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.median_filter import median_filter

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / 'docs' / 'FINAL_PREPROCESSING_CONFIG.json'
RECIPES = {
    'C07': dict(id='C07', resolution=[96,96], interpolation='bicubic', aspect_ratio_policy='stretch', steps=[], selection_metric='family-balanced 1-NN', val_accuracy=136/736),
    'C21': dict(id='C21', resolution=[64,64], interpolation='bicubic', aspect_ratio_policy='stretch', steps=[dict(operation='median', kernel_size=3)], selection_metric='original Euclidean 1-NN', val_accuracy=86/736),
}

def selected_settings():
    config = RECIPES['C21']
    if config != RECIPES.get(config.get('id')):
        raise ValueError('Unrecognized frozen preprocessing recipe')
    return config

def prepare_selected(image_rgb, config):
    if config != RECIPES.get(config.get('id')):
        raise ValueError('Unrecognized recipe')
    image = baseline_preprocessing(image_rgb, size=config['resolution'][0])
    if config['id'] == 'C21':
        image = median_filter(image, kernel_size=3)
    return image

def final_preprocessing(image_rgb, config_id="C21"):
    return prepare_selected(image_rgb, RECIPES[config_id])

def prepare_c21(image_rgb):
    return final_preprocessing(image_rgb, "C21")

def prepare_c07(image_rgb):
    return final_preprocessing(image_rgb, "C07")
