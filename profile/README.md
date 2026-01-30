# MPS Ops

High-performance PyTorch operators for Apple Silicon (M1/M2/M3/M4).

## Packages

| Package | Description | Install |
|---------|-------------|---------|
| [mps-flash-attn](https://github.com/mpsops/mps-flash-attention) | Flash Attention with O(N) memory | `pip install mps-flash-attn` |
| [mps-bitsandbytes](https://github.com/mpsops/mps-bitsandbytes) | 8-bit quantization (INT8/FP8) | `pip install mps-bitsandbytes` |
| [mps-deform-conv](https://github.com/mpsops/mps-deform-conv) | Deformable Convolution 2D | `pip install mps-deform-conv` |
| [mps-conv3d](https://github.com/mpsops/mps-conv3d) | 3D Convolution | `pip install mps-conv3d` |
| [mps-carafe](https://github.com/mpsops/mps-carafe) | CARAFE content-aware upsampling | `pip install mps-carafe` |
| [mps-correlation](https://github.com/mpsops/mps-correlation) | Correlation layer for optical flow | `pip install mps-correlation` |

Or install all at once:
```bash
pip install mpsops
```

## Why?

PyTorch's MPS backend lacks many optimized operators that CUDA has. We bridge that gap with native Metal implementations, enabling models that would otherwise fail on Apple Silicon.
