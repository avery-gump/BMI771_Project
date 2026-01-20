import torch
import numpy as np


def convert_to_torch(x, arr_type):
    assert type(x) == arr_type, f"{type(x)=}, {arr_type=}"

    if arr_type == np.ndarray:
        return torch.from_numpy(x), "cpu:0"
    elif arr_type == torch.Tensor:
        return x, x.device
    else:
        print(f"{arr_type=}")
        raise NotImplementedError


def convert_from_torch(x, arr_type):
    if arr_type == np.ndarray:
        return x.detach().cpu().numpy()
    elif arr_type == torch.Tensor:
        return x
    else:
        raise NotImplementedError


def convert_to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    else:
        raise NotImplementedError


def to_cuda(x):
    if isinstance(x, torch.Tensor):
        return x.cuda()
    elif isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().cuda()
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k] = to_cuda(v)
        return x
    elif isinstance(x, list):
        for i, e in enumerate(x):
            x[i] = to_cuda(e)
        return x
    elif isinstance(x, str):
        return x
    else:
        print(type(x))
        raise NotImplementedError


def to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    elif isinstance(x, np.ndarray):
        return x
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k] = to_cpu(v)
        return x
    elif isinstance(x, list):
        for i, e in enumerate(x):
            x[i] = to_cpu(e)
        return x
    elif isinstance(x, str):
        return x
    else:
        print(type(x))
        raise NotImplementedError


def to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k] = to_device(v, device)
        return x
    elif isinstance(x, list):
        for i, e in enumerate(x):
            x[i] = to_device(e, device)
    elif isinstance(x, str):
        return x
    else:
        print(type(x))
        raise NotImplementedError
