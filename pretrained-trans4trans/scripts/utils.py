"""Use the five metrics together or import them individually."""
from metric_scripts import _gray
from metric_scripts.canny import canny_edge_detection, canny_edge_density
from metric_scripts.sobel import sobel_gradient_magnitude, mean_sobel_gradient
from metric_scripts.laplacian import laplacian, laplacian_variance
from metric_scripts.entropy import local_entropy, mean_local_entropy
from metric_scripts.fft import fft_high_frequency_energy

__all__ = [
    "compute_texture_metrics",
    "canny_edge_detection",
    "canny_edge_density",
    "sobel_gradient_magnitude",
    "mean_sobel_gradient",
    "laplacian",
    "laplacian_variance",
    "local_entropy",
    "mean_local_entropy",
    "fft_high_frequency_energy",
]


def compute_texture_metrics(image):
    """Return five scalar measurements for one rectangular image or crop."""
    gray = _gray(image)
    return {
        "canny_edge_density": canny_edge_density(gray),
        "mean_sobel_gradient": mean_sobel_gradient(gray),
        "laplacian_variance": laplacian_variance(gray),
        "mean_local_entropy": mean_local_entropy(gray),
        "fft_high_frequency_energy": fft_high_frequency_energy(gray),
    }
