# Figure gallery

[Project overview](README.md) · Select a plot title to open the full-resolution image.

## Pretrained models

[Trans4Trans and MobileNetV3 U-Net](pretrained-trans4trans/figures/model_comparison.png)

![Trans4Trans and MobileNetV3 U-Net](pretrained-trans4trans/figures/model_comparison.png)

## Examples and activations

[Real photos and synthetic spheres](finetuned-trans4trans/figures/real_blur_vs_spheres.png)

[Activations for photos and spheres](finetuned-trans4trans/figures/real_blur_vs_spheres_activations.png)

[Two examples](finetuned-trans4trans/figures/activation_maps_2row.png)

![Two examples](finetuned-trans4trans/figures/activation_maps_2row.png)

[Activation maps](finetuned-trans4trans/figures/activation_maps.png)

[Five-model comparison](finetuned-trans4trans/figures/activation_maps_five_models.png)

## Segmentation and backgrounds

[Synthetic backgrounds](finetuned-trans4trans/figures/iou_cluster_bars.png)

![Synthetic backgrounds](finetuned-trans4trans/figures/iou_cluster_bars.png)

[IoU overview](finetuned-trans4trans/figures/iou.png)

[Background IoU at 1e-5](finetuned-trans4trans/figures/background_iou_1e-5.png)

![Background IoU at 1e-5](finetuned-trans4trans/figures/background_iou_1e-5.png)

[Real backgrounds](finetuned-trans4trans/figures/real_background_iou_1e-5.png)

[Synthetic backgrounds at 1e-5](finetuned-trans4trans/figures/synthetic_background_iou_1e-5.png)

## Texture and IoU

[All images](finetuned-trans4trans/figures/iou_total.png)

[Real photos](finetuned-trans4trans/figures/iou_real_total.png)

[Synthetic images](finetuned-trans4trans/figures/iou_synthetic_total.png)

[Synthetic images excluding outliers](finetuned-trans4trans/figures/iou_synthetic_no_outliers_total.png)

[Canny excluding noise](finetuned-trans4trans/figures/iou_synthetic_diverse_canny_no_noise.png)

| Metric | Pretrained real | Pretrained synthetic | Fine-tuning study, pretrained real | Diverse synthetic |
|---|---|---|---|---|
| Canny | [Plot](pretrained-trans4trans/figures/iou_real_canny.png) | [Plot](pretrained-trans4trans/figures/iou_synthetic_canny.png) | [Plot](finetuned-trans4trans/figures/iou_real_pretrained_canny.png) | [Plot](finetuned-trans4trans/figures/iou_synthetic_diverse_canny.png) |
| Sobel | [Plot](pretrained-trans4trans/figures/iou_real_sobel.png) | [Plot](pretrained-trans4trans/figures/iou_synthetic_sobel.png) | [Plot](finetuned-trans4trans/figures/iou_real_pretrained_sobel.png) | [Plot](finetuned-trans4trans/figures/iou_synthetic_diverse_sobel.png) |
| Laplacian | [Plot](pretrained-trans4trans/figures/iou_real_laplacian.png) | [Plot](pretrained-trans4trans/figures/iou_synthetic_laplacian.png) | [Plot](finetuned-trans4trans/figures/iou_real_pretrained_laplacian.png) | [Plot](finetuned-trans4trans/figures/iou_synthetic_diverse_laplacian.png) |
| Entropy | [Plot](pretrained-trans4trans/figures/iou_real_entropy.png) | [Plot](pretrained-trans4trans/figures/iou_synthetic_entropy.png) | [Plot](finetuned-trans4trans/figures/iou_real_pretrained_entropy.png) | [Plot](finetuned-trans4trans/figures/iou_synthetic_diverse_entropy.png) |
| FFT | [Plot](pretrained-trans4trans/figures/iou_real_fft.png) | [Plot](pretrained-trans4trans/figures/iou_synthetic_fft.png) | [Plot](finetuned-trans4trans/figures/iou_real_pretrained_fft.png) | [Plot](finetuned-trans4trans/figures/iou_synthetic_diverse_fft.png) |

## Learning rate of 1e-5

[IoU](finetuned-trans4trans/figures/1e-5/iou.png)

[IoU by cluster](finetuned-trans4trans/figures/1e-5/iou_cluster_bars.png)

[Background scatter plot](finetuned-trans4trans/figures/1e-5/background_scatter.png)

[Real image texture](finetuned-trans4trans/figures/1e-5/texture_real.png)

[Sharp background texture](finetuned-trans4trans/figures/1e-5/texture_sharp.png)

[Principal component analysis](finetuned-trans4trans/figures/1e-5/pca.png)

![Principal component analysis](finetuned-trans4trans/figures/1e-5/pca.png)

## Training curves

[Training loss by learning rate](finetuned-trans4trans/figures/lr_train.png)

![Training loss by learning rate](finetuned-trans4trans/figures/lr_train.png)

[Test loss by learning rate](finetuned-trans4trans/figures/lr_test.png)

[Training loss](finetuned-trans4trans/figures/training_loss.png)

[Test loss](finetuned-trans4trans/figures/test_loss.png)

[Real](finetuned-trans4trans/figures/loss_real.png)

[Sphere](finetuned-trans4trans/figures/loss_sphere.png)

[Diverse](finetuned-trans4trans/figures/loss_diverse.png)

[Mixed](finetuned-trans4trans/figures/loss_mixed.png)

[Loss at 1e-5](finetuned-trans4trans/figures/loss_1e-5.png)

[Loss at 3e-5](finetuned-trans4trans/figures/loss_3e-5.png)
