"""CS336 Assignment 2 (Systems), adapted to an Apple-silicon Mac.

Modules:
  benchmark        timing / memory helpers and the course's model-size table
  attention        naive (reference) attention used as the baseline
  flash_attention  FlashAttention-2 forward and backward in tiled pure PyTorch
  flash_metal      FlashAttention-2 forward and backward as Metal compute kernels
  ddp              data-parallel training wrappers on torch.distributed (gloo)
  sharded_optimizer  optimizer-state sharding (ZeRO stage 1)
"""
