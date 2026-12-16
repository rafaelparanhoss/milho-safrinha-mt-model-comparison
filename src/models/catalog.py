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
