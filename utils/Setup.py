from typing import Any, Union
import torch
import logging
import random
import numpy as np
from torch import Tensor

from config import setup_info

_GLOBAL_DEVICE: torch.device | None = None


def setup(args: Any) -> logging.Logger:
    logger = setup_logging()
    setup_info(args)
    setup_device(args)
    setup_seed(args)
    return logger


def setup_device(args: Any) -> None:
    global _GLOBAL_DEVICE

    if not hasattr(args, "device") or args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA not available, falling back to CPU.")
        args.device = "cpu"

    _GLOBAL_DEVICE = torch.device(args.device)
    args.n_gpu = torch.cuda.device_count()


def setup_seed(args: Any) -> None:
    if not hasattr(args, 'seed'):
        raise ValueError("args must contain a 'seed' attribute")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=logging.INFO
    )
    logger = logging.getLogger(__name__)
    return logger


def trans_to_cuda(variable: Union[Tensor, Any]) -> Union[Tensor, Any]:
    global _GLOBAL_DEVICE

    if _GLOBAL_DEVICE is None:
        if torch.cuda.is_available():
            _GLOBAL_DEVICE = torch.device("cuda:0")
        else:
            _GLOBAL_DEVICE = torch.device("cpu")

    if _GLOBAL_DEVICE.type == "cuda" and not torch.cuda.is_available():
        return variable

    try:
        return variable.to(_GLOBAL_DEVICE)
    except (AttributeError, RuntimeError) as e:
        logging.warning(f"Failed to transfer variable to device {_GLOBAL_DEVICE}: {e}")
        return variable
