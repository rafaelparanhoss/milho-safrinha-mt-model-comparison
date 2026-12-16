from pathlib import Path
from src.utils.files import OUTPUTS


MODEL_ORDER = [
    "U-Net 2D",
    "U-Net++",
    "DeepLabV3+",
    "FCN/VGG",
    "HRNet Lite",
    "Random Forest",
    "XGBoost",
]

MODEL_SLUG = {
    "U-Net 2D": "unet2d",
    "U-Net++": "unetpp",
    "DeepLabV3+": "deeplabv3plus",
    "FCN/VGG": "fcn_vgg",
    "HRNet Lite": "hrnet_lite",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}


# The reporting order differs from the spatial bit order above.
REPORT_ORDER = ("random_forest", "xgboost", "unet2d", "unetpp", "deeplabv3plus", "fcn_vgg", "hrnet_lite")


def state_maps(maps_dir: Path | None = None):
    paths = {}
    for model in MODEL_ORDER:
        slug = MODEL_SLUG[model]
        if maps_dir is None:
            folder = OUTPUTS / "inference" / slug / "mosaics/mt_clipped"
            path = folder / "attempt_001_milho_thr_0p50_mt.tif"
        else:
            path = maps_dir.resolve() / f"{slug}.tif"
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[slug] = path.resolve()
    return paths
