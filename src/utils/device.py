import torch


def select_device(device_config: str) -> torch.device:
    if str(device_config).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device_config))
