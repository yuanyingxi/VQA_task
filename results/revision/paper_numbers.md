# Revision control numbers (auto-generated)

## GT unanswerable rate by exclusive group (paper_default)

| Group | N | Unans rate (%) |
|---|---:|---:|
| clean | 619 | 25.20 |
| blur | 4947 | 27.51 |
| bright | 398 | 25.13 |
| dark | 328 | 27.44 |
| obstruction | 172 | 26.74 |
| framing | 1340 | 26.04 |
| rotated | 165 | 23.03 |
| other | 24 | 29.17 |

## Answerable-only delta vs clean (paper_default, ConvNeXt-B)

| Group | ΔAcc all | ΔAcc answerable-only |
|---|---:|---:|
| clean | 0.00 | 0.00 |
| blur | 0.69 | -2.68 |
| bright | -1.10 | -2.03 |
| dark | -0.63 | -4.57 |
| obstruction | 4.64 | 3.72 |
| framing | 2.54 | 0.69 |
| rotated | -5.68 | -7.95 |
| other | 4.78 | 5.14 |

## One-vs-rest vs exclusive (blur / rotated, all models mean ΔAcc)

| Model | Blur excl Δ | Blur 1vsR Δ | Rot excl Δ | Rot 1vsR Δ |
|---|---:|---:|---:|---:|
| VGG16 | -0.41 | -0.41 | -6.75 | -0.47 |
| ResNet50 | -0.99 | -0.99 | -9.59 | -1.17 |
| ViT-B | -0.71 | -0.71 | -7.29 | -0.50 |
| ConvNeXt-B | 0.69 | 0.69 | -5.68 | 0.36 |

## Priority sensitivity: rotation ΔAcc (all images)

| Model | paper_default | rotation_first | framing_first | severity_first |
|---|---:|---:|---:|---:|
| VGG16 | -6.75 | -0.47 | -6.75 | -0.92 |
| ResNet50 | -9.59 | -1.17 | -9.59 | -1.61 |
| ViT-B | -7.29 | -0.50 | -7.29 | -0.96 |
| ConvNeXt-B | -5.68 | 0.36 | -5.68 | -0.05 |