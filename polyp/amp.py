"""GPU 에 맞는 자동 정밀도. bf16 을 하드웨어로 지원하면(Ampere 이상: A100 · L4 · H100) bf16, 아니면(T4 · V100) fp16."""
import torch


def amp_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def describe():
    if not torch.cuda.is_available():
        return 'CPU'
    return f'{torch.cuda.get_device_name()} · {str(amp_dtype()).replace("torch.", "")}'
