# transparent-objects

How do background texture, blur, and training data affect Trans4Trans segmentation of transparent objects?

## Test results

Mean foreground IoU (%) across 4,428 images per test set. Higher is better.

| Test set | Pretrained | Real | Sphere | Diverse | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 86.28 | 86.39 | 82.83 | 81.35 | 85.93 |
| Synthetic | 49.49 | 55.24 | 76.77 | 91.46 | 88.73 |

Mixed training improved synthetic IoU by 39.23 percentage points over the pretrained baseline while real IoU fell by 0.35 points. See the [full breakdown by shape and split](finetuned-trans4trans/results/summary.csv).

## Experiments

- The pretrained experiments examine [background texture](pretrained-trans4trans/texture.md) and [whole-image blur](pretrained-trans4trans/blur.md).
- The [fine-tuning scripts](finetuned-trans4trans/scripts/) compare training sets. The [per-image scores](finetuned-trans4trans/results/test_iou.csv) and [paired blur tests](finetuned-trans4trans/results/paired_blur_tests_1e-5.csv) support further analysis.

## Reanalyze saved pretrained scores

From the repository root, run

```sh
python3 -m pip install numpy pandas scipy statsmodels scikit-learn matplotlib
python3 pretrained-trans4trans/scripts/analyze.py
```

Generated analyses go under `pretrained-trans4trans/scripts/run/`.

Training and fresh inference require external resources including Trans4Trans with Segmentron, PVT-Tiny weights, and the real and synthetic datasets. The original workflows use `T4T_PILOT` and `T4T_BENCH` for resource paths. Some scripts also depend on the original project's raytracer and metric_scripts modules. These resources and modules are outside this collection.
