# Transparent Objects
How do background texture, blur, and training data affect segmentation of transparent objects? 

See the [full project report](Final_Project_Report.pdf) <br>
See the [project poster](Transparent_Object_Poster.pdf)

## Test results
Mean foreground IoU (%) across 4,428 images per test set. 

| Test set | Pretrained | Real | Sphere | Diverse | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 86.28 | 86.39 | 82.83 | 81.35 | 85.93 |
| Synthetic | 49.49 | 55.24 | 76.77 | 91.46 | 88.73 |

Mixed training improved synthetic IoU by 39.23 percentage points over the pretrained baseline while real IoU fell by 0.35 points. See the [full breakdown by shape and split](finetuned-trans4trans/results/summary.csv).

![Segmentation by synthetic background](finetuned-trans4trans/figures/iou_cluster_bars.png)

[Browse all 52 figures](FIGURES.md) · [Activation maps for five models](finetuned-trans4trans/figures/activation_maps_five_models.png) · [Training curves](FIGURES.md#training-curves)

## Experiments
- The pretrained experiments examine [background texture](pretrained-trans4trans/texture.md) and [whole-image blur](pretrained-trans4trans/blur.md).
- The [fine-tuning scripts](finetuned-trans4trans/scripts/) compare training sets.
- The [per-image scores](finetuned-trans4trans/results/test_iou.csv) and [paired blur tests](finetuned-trans4trans/results/paired_blur_tests_1e-5.csv) support further analysis.
