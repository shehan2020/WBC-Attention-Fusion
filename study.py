CLASSES = ('basophil', 'eosinophil', 'lymphocyte', 'monocyte', 'neutrophil')
MODELS = ('proposed', 'concatnext', 'swin', 'dinov2', 'densenet121')
PRESETS = {name: ('adamw', 1e-4, 1e-2, 16, 'full') for name in MODELS}
CONDITIONS = ('full-minimal', 'full-processed', 'crop-minimal', 'crop-processed')
