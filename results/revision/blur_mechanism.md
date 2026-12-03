# Synthetic blur / unanswerable mechanism

| Model | Cond | Acc all | Acc ans | Acc unans-GT | PredU all | PredU on-ans | PredU on-unans |
|---|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-B | clean | 46.67 | 33.01 | 83.92 | 43.10 | 28.77 | 82.16 |
| ConvNeXt-B | blur_s5 | 47.90 | 33.12 | 88.19 | 51.15 | 38.01 | 86.96 |
| ResNet50 | clean | 45.77 | 31.75 | 83.98 | 44.39 | 30.48 | 82.30 |
| ResNet50 | blur_s5 | 47.47 | 32.32 | 88.78 | 52.71 | 39.86 | 87.75 |
| VGG16 | clean | 44.48 | 30.41 | 82.84 | 42.05 | 27.80 | 80.90 |
| VGG16 | blur_s5 | 45.73 | 30.73 | 86.62 | 49.74 | 36.77 | 85.10 |
| ViT-B | clean | 46.07 | 31.89 | 84.71 | 45.32 | 31.40 | 83.28 |
| ViT-B | blur_s5 | 47.65 | 32.51 | 88.91 | 54.02 | 41.62 | 87.84 |

Interpretation: blur raises overall Acc mainly via higher Acc on GT-unanswerable items and higher pred-unanswerable rate.
