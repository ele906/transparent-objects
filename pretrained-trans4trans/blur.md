# Whole-image blur and Trans4Trans segmentation

[Background texture analysis](texture.md)

**A 2-pixel Pillow blur improved IoU on 484 of 500 renders and reduced it on 467 of 500 real photos.** We varied Gaussian strength and kernel size separately to see how each affected segmentation.

We used the published Trans4Trans PVT-Tiny weights without fine-tuning and a foreground threshold of 0.5. Intersection over union (IoU) measures the overlap between predicted and annotated foreground divided by their union. Higher is better.

## Whole-image blur on 1,000 images

We sampled 500 sharp renders from 1,000 synthetic scenes and 500 photos from the 1,000-image Trans10K-v2 validation split. Using seed 429, we kept the original 100 examples in each group and randomly selected 400 more without replacement. For the initial Pillow comparison we evaluated all 1,000 images twice with the same checkpoint, first on the original and then on a copy with a **2-pixel Gaussian blur applied to the entire image**, including the object and its outline.

| Sample | Original IoU | Blurred IoU | Mean change in points (95% CI) | Improved | Worsened | Tied |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic | 56.70% | 93.41% | **+36.71** (+34.41 to +38.98) | 484 | 16 | 0 |
| Real photos | 86.82% | 74.31% | **−12.51** (−13.90 to −11.19) | 33 | 467 | 0 |

Change is blurred minus original IoU in percentage points. We calculated each confidence interval by resampling matched images 10,000 times. The [per-image scores](results/whole_image_blur/scores_500.csv) and [summary](results/whole_image_blur/summary_500.csv) cover these two samples. The full [1,000-photo validation set](results/data/real_transformer_scores.csv) averaged 86.9% IoU before blur.

### Does changing Gaussian σ affect IoU?

We applied OpenCV Gaussian blur to the same 500 renders and 500 photos, keeping the kernel fixed at 31×31 pixels. Increasing σ spreads the weight over more neighboring pixels. The earlier Pillow radius-2 comparison uses a different implementation, so its scores differ slightly from OpenCV at σ = 2.

![Mean segmentation IoU against Gaussian sigma for 500 synthetic renders and 500 real photos](results/whole_image_blur/sigma_iou.png)

| σ (pixels) | Synthetic IoU | Real IoU |
|---|---:|---:|
| Original | 56.70% | 86.82% |
| 0.5 | 52.13% | 86.52% |
| 1.0 | 82.62% | 83.68% |
| 1.5 | 90.75% | 79.20% |
| 2.0 | 93.30% | 74.80% |
| 2.5 | 93.32% | 69.30% |
| 3.0 | 91.87% | 64.51% |
| 3.5 | 89.75% | 60.57% |
| 4.0 | 85.96% | 57.31% |
| 4.5 | 82.04% | 54.74% |
| 5.0 | 77.83% | 52.28% |

Synthetic IoU peaked near σ = 2–2.5. Moving from 2 to 2.5 changed synthetic IoU by just +0.02 points (95% interval −0.43 to +0.48) and reduced real IoU by 5.50 points (−6.22 to −4.82). The [paired comparison](results/whole_image_blur/sigma_contrast.csv) is exploratory because we selected these settings after inspecting the sweep. Every tested σ reduced average real-photo IoU.

![Mean IoU change at fixed kernel size](results/whole_image_blur/sigma.png)

### Does kernel size matter at fixed σ?

At σ = 2 pixels, small kernels truncate the Gaussian. Increasing the width from 3 to 13 pixels raised synthetic IoU and reduced real-photo IoU. The 13×13, 19×19 and 25×25 kernels gave identical per-image IoU in this run.

| Kernel | Synthetic IoU | Real IoU |
|---|---:|---:|
| Original | 56.70% | 86.82% |
| 3×3 | 78.66% | 84.49% |
| 5×5 | 90.67% | 79.99% |
| 7×7 | 92.97% | 76.49% |
| 9×9 | 93.16% | 74.91% |
| 13×13 | 93.30% | 74.80% |
| 19×19 | 93.30% | 74.80% |
| 25×25 | 93.30% | 74.80% |

![Fixed sigma and jointly varied kernel and sigma](results/whole_image_blur/kernels.png)

The two plots with error bars show changes from the unfiltered input with pointwise 95% intervals from 10,000 paired bootstrap resamples. We used reflected borders and the same pretrained weights throughout. The two sweeps include reruns of the original and Pillow controls. Their individual IoUs differed from the initial run by less than 0.016 percentage points.

[Kernel scores](results/whole_image_blur/kernel_scores.csv) · [Kernel summary](results/whole_image_blur/kernel_summary.csv) · [Sigma scores](results/whole_image_blur/sigma_scores.csv) · [Sigma summary](results/whole_image_blur/sigma_summary.csv)

## Conclusion

For these renders, synthetic IoU peaked around σ = 2–2.5 pixels. On real photos, the original images achieved the highest mean IoU. We recommend keeping real photos unblurred by default. Blurring only the background in a real photograph remains untested.

## Reproduce the results

From this directory, run `python3 scripts/analyze.py` to regenerate the summaries and plots in `scripts/run/analysis/`. This requires NumPy, pandas, SciPy, statsmodels, scikit-learn and Matplotlib.
