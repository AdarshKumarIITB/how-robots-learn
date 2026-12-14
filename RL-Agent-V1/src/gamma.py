"""Per-step discount gamma(k, H) = 1 - k * 0.02 / H (task 0.10)."""


def gamma(k: int, H: int) -> float:
    if isinstance(k, bool) or isinstance(H, bool) or not isinstance(k, int) or not isinstance(H, int):
        raise ValueError(f"k and H must be integers, got k={k!r}, H={H!r}")
    if H <= 0:
        raise ValueError(f"H must be positive, got {H}")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    result = 1.0 - k * 0.02 / H
    if result <= 0.0:
        raise ValueError(f"gamma must be positive, got {result} for k={k}, H={H}")
    return result
