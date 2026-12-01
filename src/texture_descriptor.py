"""From-scratch uniform LBP and GLCM features for prepared RGB images."""

import numpy as np


LBP_OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1),
               (0, -1), (1, -1), (1, 0), (1, 1))
LBP_BINS = len(LBP_OFFSETS) + 2
LBP_GRID = (2, 2)
GLCM_LEVELS = 16
GLCM_DISTANCES = (1, 2)
GLCM_DIRECTIONS = ((0, (0, 1)), (45, (-1, 1)), (90, (-1, 0)), (135, (-1, -1)))
GLCM_STATS = ('contrast', 'homogeneity', 'energy', 'correlation', 'entropy')
GLCM_RANGE = 3.0

TEXTURE_SETTINGS = {
    'lbp': {'radius_pixels': 1, 'window': [3, 3], 'neighbours': len(LBP_OFFSETS),
            'uniform_bins': LBP_BINS, 'grid': LBP_GRID, 'border': 'valid centres only'},
    'glcm': {'levels': GLCM_LEVELS, 'distances': GLCM_DISTANCES,
             'angles_degrees': [angle for angle, _ in GLCM_DIRECTIONS],
             'statistics': GLCM_STATS, 'symmetric': True, 'normalised': True,
             'z_score_gray_range': [-GLCM_RANGE, GLCM_RANGE]},
}

_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114])
_LEVEL_VALUES = np.arange(GLCM_LEVELS)
_SQUARED_DIFFERENCE = (_LEVEL_VALUES[:, None] - _LEVEL_VALUES[None, :]) ** 2
_HOMOGENEITY_DENOMINATOR = 1 + _SQUARED_DIFFERENCE


def _uniform_lbp_codes():
    patterns = np.arange(1 << len(LBP_OFFSETS), dtype=np.uint8)
    bits = (patterns[:, None] >> np.arange(len(LBP_OFFSETS))) & 1
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=1), axis=1)
    return np.where(transitions <= 2, bits.sum(axis=1), LBP_BINS - 1).astype(np.uint8)


_UNIFORM_LBP_CODES = _uniform_lbp_codes()


def _grayscale(image_rgb, min_size):
    if (image_rgb.ndim != 3 or image_rgb.shape[2] != 3
            or min(image_rgb.shape[:2]) < min_size):
        raise ValueError(f'Expected an RGB image at least {min_size} × {min_size}.')
    if image_rgb.dtype not in (np.uint8, np.float32):
        raise ValueError('Expected RGB uint8 or finite float32 z-score values.')
    if image_rgb.dtype == np.float32 and not np.isfinite(image_rgb).all():
        raise ValueError('Float32 z-score values must be finite.')
    return image_rgb @ _GRAY_WEIGHTS


def lbp_code_image(image_rgb):
    """Encode the valid centres of a radius-one 3 × 3 neighbourhood."""
    gray = _grayscale(image_rgb, min_size=3)
    height, width = gray.shape
    center = gray[1:-1, 1:-1]
    pattern = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(LBP_OFFSETS):
        neighbour = gray[1 + dy:height - 1 + dy, 1 + dx:width - 1 + dx]
        pattern |= (neighbour >= center).astype(np.uint8) << bit
    return _UNIFORM_LBP_CODES[pattern]


def extract_lbp(image_rgb):
    """Return the whole-image uniform LBP histogram and four cell histograms."""
    codes = lbp_code_image(image_rgb)
    if any(length < cells for length, cells in zip(codes.shape, LBP_GRID)):
        raise ValueError('The LBP cell grid requires an RGB image at least 4 × 4.')
    regions = [cell for row in np.array_split(codes, LBP_GRID[0], axis=0)
               for cell in np.array_split(row, LBP_GRID[1], axis=1)]
    counts = np.stack([np.bincount(region.ravel(), minlength=LBP_BINS) for region in regions])
    whole = counts.sum(axis=0) / codes.size
    cells = counts / np.asarray([region.size for region in regions])[:, None]
    return np.concatenate((whole, cells.ravel())).astype(np.float32)


def _quantize(image_rgb):
    gray = _grayscale(image_rgb, min_size=1 + max(GLCM_DISTANCES))
    if image_rgb.dtype == np.uint8:
        scaled = gray / 255.0
    else:
        scaled = (gray + GLCM_RANGE) / (2 * GLCM_RANGE)
    bins = (np.clip(scaled, 0.0, 1.0) * GLCM_LEVELS).astype(np.intp)
    return np.minimum(bins, GLCM_LEVELS - 1)


def _cooccurrence(quantized, source_codes, dy, dx):
    height, width = quantized.shape
    source = source_codes[max(0, -dy):min(height, height - dy),
                          max(0, -dx):min(width, width - dx)]
    target = quantized[max(0, dy):min(height, height + dy),
                       max(0, dx):min(width, width + dx)]
    pairs = source + target
    counts = np.bincount(pairs.ravel(), minlength=GLCM_LEVELS ** 2)
    counts = counts.reshape(GLCM_LEVELS, GLCM_LEVELS)
    symmetric = counts + counts.T
    return symmetric / symmetric.sum()


def _glcm_statistics(matrix):
    marginal = matrix.sum(axis=1)
    centered = _LEVEL_VALUES - marginal @ _LEVEL_VALUES
    variance = marginal @ (centered ** 2)
    correlation = centered @ matrix @ centered / variance if variance > 0.0 else 1.0
    positive = matrix[matrix > 0.0]
    return (
        (matrix * _SQUARED_DIFFERENCE).sum(),
        (matrix / _HOMOGENEITY_DENOMINATOR).sum(),
        np.sqrt((matrix ** 2).sum()),
        correlation,
        -(positive * np.log2(positive)).sum(),
    )


def extract_glcm(image_rgb):
    """Return five symmetric GLCM statistics for each distance and direction."""
    quantized = _quantize(image_rgb)
    source_codes = GLCM_LEVELS * quantized
    return np.asarray([
        _glcm_statistics(_cooccurrence(quantized, source_codes, distance * dy, distance * dx))
        for distance in GLCM_DISTANCES for _, (dy, dx) in GLCM_DIRECTIONS
    ], dtype=np.float32).ravel()


def texture_feature_dictionaries(preprocessing):
    """Describe each exported column with the image preparation used for the run."""
    rows, columns = LBP_GRID
    regions = ['whole'] + [f'cell_{r}_{c}' for r in range(rows) for c in range(columns)]
    lbp = [
        (f'lbp_{region}_code_{code}',
         f'Fraction of valid centres in {region} with rotation-invariant uniform code {code} '
         'in the radius-one 3 × 3 window. Code 9 groups nonuniform patterns.')
        for region in regions for code in range(LBP_BINS)
    ]
    formulas = (
        'sum P[i,j] * (i-j)^2',
        'sum P[i,j] / (1+(i-j)^2)',
        'sqrt(sum P[i,j]^2)',
        'covariance / marginal variance; 1 for zero variance',
        '-sum P[i,j] * log2(P[i,j]) over positive entries',
    )
    glcm = [
        (f'glcm_d{distance}_a{angle}_{name}',
         f'{formula} using a symmetric probability GLCM with {GLCM_LEVELS} bins '
         f'and row/column offset ({distance * dy}, {distance * dx}).')
        for distance in GLCM_DISTANCES for angle, (dy, dx) in GLCM_DIRECTIONS
        for name, formula in zip(GLCM_STATS, formulas)
    ]
    return {
        method: [
            {'index': index, 'name': name, 'method': method, 'computation': computation,
             'preprocessing': preprocessing, 'resolution': preprocessing['resolution']}
            for index, (name, computation) in enumerate(features)
        ]
        for method, features in (('lbp', lbp), ('glcm', glcm))
    }
