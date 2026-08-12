from __future__ import annotations

import math
import re
from collections.abc import Mapping

import torch


_LAYER_NAME_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)$")


def parse_layer_fraction_spec(spec: str, total_layers: int) -> list[int]:
    """Resolve a fraction/range layer spec against a transformer depth.

    Fractions follow ``layer_index / total_layers`` and layer indexes are counted
    from the input side. Ranges are inclusive.
    """

    if total_layers <= 0:
        raise ValueError(f"total_layers must be positive, got {total_layers}")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("steering layer_fractions must be a non-empty string")

    layer_indices: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"empty layer selector in {spec!r}")

        if "-" in part:
            bounds = [item.strip() for item in part.split("-")]
            if len(bounds) != 2 or not bounds[0] or not bounds[1]:
                raise ValueError(f"invalid layer range selector {part!r}")
            start_fraction = _parse_fraction(bounds[0])
            end_fraction = _parse_fraction(bounds[1])
            if start_fraction > end_fraction:
                raise ValueError(f"descending layer range selector {part!r}")

            start_idx = math.ceil(start_fraction * total_layers - 1e-12)
            end_idx = math.floor(end_fraction * total_layers + 1e-12)
            start_idx = max(0, min(total_layers - 1, start_idx))
            end_idx = max(0, min(total_layers - 1, end_idx))
            layer_indices.update(range(start_idx, end_idx + 1))
        else:
            fraction = _parse_fraction(part)
            layer_idx = int(round(fraction * total_layers))
            layer_indices.add(max(0, min(total_layers - 1, layer_idx)))

    if not layer_indices:
        raise ValueError(f"layer selector {spec!r} did not resolve to any layers")
    return sorted(layer_indices)


def find_transformer_layers(module: torch.nn.Module) -> Mapping[int, torch.nn.Module]:
    """Find common HF-style transformer block modules by layer index."""

    layers: dict[int, torch.nn.Module] = {}
    for name, submodule in module.named_modules():
        match = _LAYER_NAME_RE.search(name)
        if match is None:
            continue
        layers[int(match.group(1))] = submodule

    if not layers:
        raise ValueError(
            "Could not find transformer layers. Expected module names like "
            "'model.layers.0', 'transformer.h.0', or 'model.blocks.0'."
        )

    expected = list(range(max(layers) + 1))
    missing = [idx for idx in expected if idx not in layers]
    if missing:
        raise ValueError(f"Transformer layer indexes are not contiguous; missing {missing}")
    return layers


def resolve_fractional_layer_modules(
    module: torch.nn.Module,
    layer_fraction_spec: str,
    *,
    expected_total_layers: int | None = None,
    expected_layer_indices: list[int] | None = None,
) -> dict[int, torch.nn.Module]:
    layers = find_transformer_layers(module)
    if expected_total_layers is not None and len(layers) != expected_total_layers:
        raise ValueError(
            "Steering transformer depth violates the configured contract: "
            f"discovered={len(layers)} expected={expected_total_layers}"
        )
    layer_indices = parse_layer_fraction_spec(layer_fraction_spec, len(layers))
    if expected_layer_indices is not None and layer_indices != list(expected_layer_indices):
        raise ValueError(
            "Steering layer resolution violates the configured contract: "
            f"resolved={layer_indices} expected={list(expected_layer_indices)} "
            f"fractions={layer_fraction_spec!r} total_layers={len(layers)}"
        )
    return {idx: layers[idx] for idx in layer_indices}


def _parse_fraction(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise ValueError(f"invalid layer fraction {value!r}") from exc
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"layer fraction must be in [0, 1], got {fraction}")
    return fraction
