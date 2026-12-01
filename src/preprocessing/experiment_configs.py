"""Fixed one-operation-at-a-time colour preprocessing experiments."""
from dataclasses import dataclass, asdict
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.mean_filter import mean_filter
from src.preprocessing.gaussian_filter import gaussian_filter
from src.preprocessing.median_filter import median_filter
from src.preprocessing.histogram_equalisation import histogram_equalise
from src.preprocessing.contrast_stretching import contrast_stretch
from src.preprocessing.intensity_normalisation import normalise_intensity


@dataclass(frozen=True)
class Config:
    id: str
    size: int = 128
    operation: str = 'none'
    kernel_size: int | None = None
    sigma: float | None = None
    mode: str | None = None

    def metadata(self):
        return dict(**asdict(self), resolution=[self.size, self.size],
                    interpolation='bicubic', aspect_ratio_policy='stretch',
                    order='resize then optional operation',
                    intensity_normalisation='per-image global RGB z-score' if self.operation == 'intensity_normalisation' else None)


CONFIGS = {c.id: c for c in (
    Config('C00'), Config('C01', operation='mean', kernel_size=3),
    Config('C02', operation='gaussian', kernel_size=7, sigma=1.0),
    Config('C03', operation='median', kernel_size=3),
    Config('C04', operation='histogram_equalisation', mode='hsv_value'),
    Config('C05', operation='contrast_stretching', mode='hsv_value'),
    Config('C06', operation='intensity_normalisation'), Config('C07', size=96), Config('C08', size=64),
)}
BLOCKED = {}

def prepare(image_rgb, config):
    image = baseline_preprocessing(image_rgb, size=config.size)
    op = config.operation
    if op == 'none': return image
    if op == 'mean': return mean_filter(image, kernel_size=config.kernel_size)
    if op == 'gaussian': return gaussian_filter(image, kernel_size=config.kernel_size, sigma=config.sigma)
    if op == 'median': return median_filter(image, kernel_size=config.kernel_size)
    if op == 'histogram_equalisation': return histogram_equalise(image)
    if op == 'contrast_stretching': return contrast_stretch(image, mode=config.mode)
    if op == 'intensity_normalisation': return normalise_intensity(image)
    raise ValueError(f'Unsupported operation: {op}')
