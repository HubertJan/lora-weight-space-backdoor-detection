from collections.abc import Sequence

import torch

_MASK64 = 0xFFFFFFFFFFFFFFFF


def per_list_generator(
    global_seed: int,
    indices: Sequence[int],
    device: str = "cpu",
) -> torch.Generator:
    """Deterministic generator keyed by (global_seed, list of ints).

    - Order-sensitive: [1,2,3] != [3,2,1]
    - Stable across processes/workers and independent of global RNG state.
    """
    s = splitmix64(global_seed & _MASK64)
    s ^= _mix_list(indices)
    s = splitmix64(s)  # final avalanche
    g = torch.Generator(device)
    g.manual_seed(s)
    return g


def _mix_list(ints: Sequence[int]) -> int:
    acc = splitmix64(0x243F6A8885A308D3 ^ (len(ints) & _MASK64))
    for v in ints:
        # Map Python int to unsigned 64-bit two's complement domain
        u = v & _MASK64
        acc = splitmix64(acc ^ splitmix64(u))
    return acc


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = x
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & _MASK64
    z ^= z >> 31
    return z & _MASK64
