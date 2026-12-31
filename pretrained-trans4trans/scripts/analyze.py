import subprocess
import sys
from paths import HERE


def run(script, *options):
    print("Running", script, *options, flush=True)
    subprocess.run([sys.executable, HERE / script, *options], check=True)


if __name__ == "__main__":
    # Make pairs.csv first so we can match each sharp image to its blurred version.
    run("analyze_pairs.py")

    # Compare whole-image blur, kernel sizes and sigma values.
    run("summarize_blur.py")
    run("summarize_kernels.py")
    run("summarize_kernels.py", "--sigma-only")

    # Use the saved texture measurements for both datasets.
    run("analyze_texture.py")
