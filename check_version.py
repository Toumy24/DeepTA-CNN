import torch
print(f"PyTorch版本：{torch.__version__}")
print(f"CUDA支持：{torch.cuda.is_available()}")
print(f"是否有set_allocator_settings：{hasattr(torch.cuda.memory, 'set_allocator_settings')}")
print(f"是否有_set_allocator_settings：{hasattr(torch.cuda.memory, '_set_allocator_settings')}")