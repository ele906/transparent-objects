# Background texture and Trans4Trans segmentation

We used the published Trans4Trans PVT-Tiny weights without fine-tuning and a foreground threshold of 0.5. Intersection over union (IoU) measures the overlap between predicted and annotated foreground divided by their union. Higher is better.

## Background texture in 1,000 matched scenes

We rendered 1,000 glass spheres against striped, checkerboard and spotted patterns at 512 × 512 pixels. Each scene produced two images with identical geometry, silhouette and reflection settings. The renderer blurred one copy of the backdrop with a 5-pixel Gaussian radius and matched its luminance contrast to the sharp version before tracing rays. We held the camera and sphere fixed within each pair, so the blur changed what was visible behind and through the glass without smoothing the finished image.

Sharpening the backdrop reduced IoU in **957 of 1,000 pairs**. Mean IoU fell from **85.92% to 57.32%**, a loss of **28.60 percentage points** (95% paired bootstrap interval 26.98–30.16). We estimated the interval by resampling whole pairs 10,000 times.

| Pattern | Pairs | Mean loss in IoU points |
|---|---:|---:|
| Stripes | 332 | 39.35 |
| Spots | 332 | 24.50 |
| Checkerboards | 336 | 22.02 |

![Matched IoU and changes in Canny density and Sobel magnitude by background pattern](results/synthetic_1000/texture.png)

## Does background texture predict segmentation accuracy?

We compared the same visible background region on 1,000 Trans10K-v2 photos and 1,000 sharp synthetic renders. We also measured the blurred version of every render. Each measurement uses the annotated mask to locate the background, so this analysis assumes access to ground truth.

The table reports Pearson r and Spearman ρ with **IoU**. A negative value means higher texture measurements tended to accompany lower accuracy.

| Metric | Sharp renders r | Sharp renders ρ | Real photos r | Real photos ρ |
|---|---:|---:|---:|---:|
| Canny edge density | −0.078 | −0.163 | −0.014 | −0.032 |
| Mean Sobel magnitude | −0.135 | −0.203 | −0.081 | −0.120 |
| Laplacian variance | +0.014 | −0.057 | −0.075 | −0.155 |
| Mean local entropy | −0.097 | −0.097 | +0.013 | +0.017 |
| FFT high-frequency energy fraction | +0.109 | +0.083 | −0.014 | −0.016 |

| Real photos | Sharp synthetic renders |
|---|---|
| ![Canny edge density vs. IoU, real](figures/iou_real_canny.png) | ![Canny edge density vs. IoU, synthetic](figures/iou_synthetic_canny.png) |
| ![Mean Sobel magnitude vs. IoU, real](figures/iou_real_sobel.png) | ![Mean Sobel magnitude vs. IoU, synthetic](figures/iou_synthetic_sobel.png) |
| ![Laplacian variance vs. IoU, real](figures/iou_real_laplacian.png) | ![Laplacian variance vs. IoU, synthetic](figures/iou_synthetic_laplacian.png) |
| ![Mean local entropy vs. IoU, real](figures/iou_real_entropy.png) | ![Mean local entropy vs. IoU, synthetic](figures/iou_synthetic_entropy.png) |
| ![FFT high-frequency fraction vs. IoU, real](figures/iou_real_fft.png) | ![FFT high-frequency fraction vs. IoU, synthetic](figures/iou_synthetic_fft.png) |

![Scatterplots of five exterior texture measurements against real and synthetic IoU and paired synthetic IoU loss](results/texture_analysis/exterior.png)

### How much do the five metrics improve prediction?

We compared linear regressions on identical five-fold splits within each dataset. The table gives held-out root mean squared error in IoU percentage points. Lower is better. Every column includes the controls.

| Prediction target | Controls only | Add Canny and Sobel | Add all five |
|---|---:|---:|---:|
| Real photo IoU | 11.69 | 11.72 | 11.78 |
| Sharp render IoU | 22.70 | 20.63 | 19.42 |
| Blurred render IoU | 13.48 | 12.55 | 10.52 |
| Synthetic IoU loss from sharpening | 23.60 | 23.22 | 21.64 |

**The five measures together improved predictions on renders but gave no RMSE improvement on real photos.** Individually, all five had weak correlations with IoU on sharp renders and real photos. The paired analysis predicts IoU loss (blurred minus sharp, in percentage points) from texture changes (sharp minus blurred) and applies only to synthetic images because the real photos lack matched background-only edits.

Synthetic controls include sphere radius, position and pattern family. Real-photo controls include foreground area fraction, boundary strength, interior edge density and dominant category. The groups have different controls and IoU distributions, so compare models within each row.

### How we measured texture

We measured texture in a band more than 4 and at most 40 pixels outside the silhouette. Canny density is the fraction of edge pixels at thresholds 25 and 60. Mean Sobel magnitude measures gradient strength using 3 × 3 kernels scaled by 1/8 on grayscale intensities in [0, 1]. Laplacian variance measures variation in the grayscale second derivative. Local entropy measures intensity diversity in 9 × 9 neighborhoods. For FFT, we averaged the fraction of non-DC power at or above 0.15 cycles per pixel over up to 64 Hann-windowed 16 × 16 patches fully inside the band. This avoids artificial edges from masking. Background locations come from the original images before any whole-image blur.

[Exterior measurements](results/texture_analysis/features.csv) · [Unobstructed synthetic backdrops](results/texture_analysis/backdrop.csv) · [Correlations](results/texture_analysis/correlations.csv) · [Regression coefficients and HC3 intervals](results/texture_analysis/regression.csv) · [Cross-validation results](results/texture_analysis/models.csv)

## Conclusion

Sharpening the backdrop reduced IoU most on striped scenes. The five texture metrics improved prediction on synthetic scenes but did not reduce held-out RMSE on real photos. The controlled experiment covers one shape family and one checkpoint.

## Reproduce the results

[Image scores](results/synthetic_1000/scores.csv) and [paired differences](results/synthetic_1000/pairs.csv) contain the model and texture measurements.

From this directory, run `python3 scripts/analyze.py` to regenerate the summaries and plots in `scripts/run/analysis/`. This requires NumPy, pandas, SciPy, statsmodels, scikit-learn and Matplotlib.
