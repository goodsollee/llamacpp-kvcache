#!/usr/bin/env python3
"""
Sparse KV Converter: full KV cache + KVZip mask → sparse KV file (SPRV format).

Takes a llama.cpp full KV cache file and a per-layer mask, extracts only the
kept positions per layer, and writes the sparse KV file.

Usage:
    python3 sparse_kv_converter.py \
        --full-kv /path/to/full.kvcache \
        --mask /path/to/mask.json \
        --output /path/to/sparse.kvcache

Mask JSON format (from KVZip export):
{
    "n_layers": 28,
    "n_heads_kv": 4,
    "ctx_len": 512,
    "per_layer_kept_positions": [
        [0, 1, 5, 10, ...],   // layer 0
        [0, 2, 3, 8, ...],    // layer 1
        ...
    ]
}

Or with PyTorch mask tensor (.pt):
    valid: bool tensor (n_layers, n_heads_kv, ctx_len)
    → per-layer head union → kept positions
"""

import argparse
import json
import os
import struct
import sys

SPARSE_KV_MAGIC   = 0x53505256  # "SPRV"
SPARSE_KV_VERSION = 1


def read_full_kv_cache(path: str) -> bytes:
    """Read full KV cache file (llama.cpp state format)."""
    with open(path, "rb") as f:
        return f.read()


def load_mask_json(path: str) -> list:
    """Load per-layer kept positions from JSON mask file."""
    with open(path, "r") as f:
        data = json.load(f)

    if "per_layer_kept_positions" in data:
        return data["per_layer_kept_positions"]

    raise ValueError(f"Unsupported mask JSON format. Keys: {list(data.keys())}")


def load_mask_pt(path: str) -> list:
    """Load per-layer kept positions from PyTorch mask tensor."""
    try:
        import torch
    except ImportError:
        print("ERROR: torch required for .pt mask files", file=sys.stderr)
        sys.exit(1)

    data = torch.load(path, map_location="cpu", weights_only=True)

    if isinstance(data, torch.Tensor):
        valid = data.bool()
    elif isinstance(data, dict):
        for key in ["valid", "mask", "kv_valid", "kv_mask"]:
            if key in data:
                valid = data[key].bool()
                break
        else:
            raise ValueError(f"Unknown dict keys: {list(data.keys())}")
    else:
        raise ValueError(f"Unknown format: {type(data)}")

    assert valid.dim() == 3, f"Expected 3D tensor (n_layers, n_heads_kv, ctx_len), got {valid.dim()}D"
    n_layers, n_heads_kv, ctx_len = valid.shape

    # Per-layer head union: position kept if ANY head keeps it
    layer_union = valid.any(dim=1)  # (n_layers, ctx_len)

    per_layer_kept = []
    for il in range(n_layers):
        kept = layer_union[il].nonzero(as_tuple=True)[0].tolist()
        per_layer_kept.append(kept)

    print(f"Mask: {n_layers} layers, {n_heads_kv} KV heads, {ctx_len} ctx")
    ratios = [len(k)/ctx_len for k in per_layer_kept]
    print(f"Effective ratios: min={min(ratios):.3f}, max={max(ratios):.3f}, mean={sum(ratios)/len(ratios):.3f}")

    return per_layer_kept


def parse_full_kv_state(data: bytes, n_layers: int) -> dict:
    """Parse a llama.cpp full state KV cache (seq_id=0 format).

    This parses the sequence-specific format written by state_write().
    Returns per-layer K and V data organized by cell position.
    """
    # The llama.cpp state format for single-sequence KV cache:
    # n_stream (uint32)
    # For each stream:
    #   cell_count (uint32)
    #   For each cell: pos (int32) + n_seq_id (uint32) + seq_ids (int32[])
    #   v_trans (uint32) + n_layer (uint32)
    #   For each layer: k_type(int32) + k_row_size(uint64) + k_data
    #   For each layer (non-trans): v_type(int32) + v_row_size(uint64) + v_data
    #   For each layer (trans): v_type(int32) + v_size_el(uint32) + n_embd_v_gqa(uint32) + v_data

    offset = 0

    def read_u32():
        nonlocal offset
        val = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        return val

    def read_i32():
        nonlocal offset
        val = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        return val

    def read_u64():
        nonlocal offset
        val = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        return val

    def read_bytes(n):
        nonlocal offset
        result = data[offset:offset+n]
        offset += n
        return result

    n_stream = read_u32()
    assert n_stream == 1, f"Expected 1 stream, got {n_stream}"

    cell_count = read_u32()
    print(f"Full KV: {cell_count} cells")

    # Read metadata: positions
    positions = []
    for _ in range(cell_count):
        pos = read_i32()
        n_seq_id = read_u32()
        for _ in range(n_seq_id):
            read_i32()  # seq_id, discard
        positions.append(pos)

    # Read data section
    v_trans = read_u32()
    n_layer_file = read_u32()
    assert n_layer_file == n_layers, f"Layer mismatch: {n_layer_file} vs {n_layers}"

    result = {
        "positions": positions,
        "cell_count": cell_count,
        "v_trans": v_trans,
        "layers": [],
    }

    # Read K data for all layers
    k_data_list = []
    for li in range(n_layers):
        k_type = read_i32()
        k_row_size = read_u64()
        k_data = read_bytes(cell_count * k_row_size)
        k_data_list.append({
            "k_type": k_type,
            "k_row_size": k_row_size,
            "k_data": k_data,
        })

    # Read V data for all layers
    v_data_list = []
    if not v_trans:
        for li in range(n_layers):
            v_type = read_i32()
            v_row_size = read_u64()
            v_data = read_bytes(cell_count * v_row_size)
            v_data_list.append({
                "v_type": v_type,
                "v_row_size": v_row_size,
                "v_data": v_data,
            })
    else:
        for li in range(n_layers):
            v_type = read_i32()
            v_size_el = read_u32()
            n_embd_v_gqa = read_u32()
            # Read transposed V: for each embedding dim, read cell_count elements
            v_data = read_bytes(cell_count * n_embd_v_gqa * v_size_el)
            v_data_list.append({
                "v_type": v_type,
                "v_size_el": v_size_el,
                "n_embd_v_gqa": n_embd_v_gqa,
                "v_data": v_data,
            })

    for li in range(n_layers):
        result["layers"].append({
            "k": k_data_list[li],
            "v": v_data_list[li],
        })

    return result


def write_sparse_kv(output_path: str, full_kv: dict, per_layer_kept: list):
    """Write sparse KV file in SPRV format."""
    n_layers = len(full_kv["layers"])
    positions = full_kv["positions"]
    cell_count = full_kv["cell_count"]
    v_trans = full_kv["v_trans"]

    # Build position-to-cell-index mapping
    pos_to_idx = {}
    for ci, pos in enumerate(positions):
        pos_to_idx[pos] = ci

    with open(output_path, "wb") as f:
        # Header
        f.write(struct.pack("<I", SPARSE_KV_MAGIC))
        f.write(struct.pack("<I", SPARSE_KV_VERSION))
        f.write(struct.pack("<I", n_layers))
        f.write(struct.pack("<I", cell_count))  # original_n_cells
        f.write(struct.pack("<I", v_trans))

        total_kept = 0

        for li in range(n_layers):
            kept_positions = sorted(per_layer_kept[li])
            n_kept = len(kept_positions)
            total_kept += n_kept

            f.write(struct.pack("<I", n_kept))

            # Write kept positions
            if n_kept > 0:
                f.write(struct.pack(f"<{n_kept}I", *kept_positions))

            layer = full_kv["layers"][li]
            k_info = layer["k"]
            v_info = layer["v"]

            # Write K type and row size
            f.write(struct.pack("<i", k_info["k_type"]))
            f.write(struct.pack("<Q", k_info["k_row_size"]))

            # Write kept K rows
            k_row_size = k_info["k_row_size"]
            k_data = k_info["k_data"]
            for pos in kept_positions:
                ci = pos_to_idx[pos]
                row_start = ci * k_row_size
                f.write(k_data[row_start:row_start + k_row_size])

            # Write V type
            f.write(struct.pack("<i", v_info["v_type"]))

            if not v_trans:
                v_row_size = v_info["v_row_size"]
                f.write(struct.pack("<Q", v_row_size))
                v_data = v_info["v_data"]
                for pos in kept_positions:
                    ci = pos_to_idx[pos]
                    row_start = ci * v_row_size
                    f.write(v_data[row_start:row_start + v_row_size])
            else:
                v_size_el = v_info["v_size_el"]
                n_embd_v_gqa = v_info["n_embd_v_gqa"]
                f.write(struct.pack("<I", v_size_el))
                f.write(struct.pack("<I", n_embd_v_gqa))
                v_data = v_info["v_data"]
                # V data layout: for each embedding dim j, cell_count elements
                for pos in kept_positions:
                    ci = pos_to_idx[pos]
                    # Write all embedding dims for this cell
                    for j in range(n_embd_v_gqa):
                        src_offset = (ci + j * cell_count) * v_size_el
                        f.write(v_data[src_offset:src_offset + v_size_el])

    file_size = os.path.getsize(output_path)
    avg_kept = total_kept / n_layers
    compression = file_size / len(full_kv["layers"][0]["k"]["k_data"]) if cell_count > 0 else 0

    print(f"\nSparse KV written: {output_path}")
    print(f"  File size: {file_size:,} bytes")
    print(f"  Avg kept per layer: {avg_kept:.0f}/{cell_count} ({avg_kept/cell_count*100:.1f}%)")
    print(f"  Layers: {n_layers}")


def export_mask_from_kvzip(valid_tensor, output_path: str):
    """Export KVZip mask to JSON for the converter.

    Args:
        valid_tensor: bool tensor (n_layers, n_heads_kv, ctx_len) from KVZip
        output_path: path to write mask.json
    """
    import torch
    assert valid_tensor.dim() == 3

    layer_union = valid_tensor.bool().any(dim=1)  # (n_layers, ctx_len)
    n_layers, ctx_len = layer_union.shape

    per_layer_kept = []
    for il in range(n_layers):
        kept = layer_union[il].nonzero(as_tuple=True)[0].tolist()
        per_layer_kept.append(kept)

    mask_data = {
        "n_layers": n_layers,
        "n_heads_kv": valid_tensor.shape[1],
        "ctx_len": ctx_len,
        "per_layer_kept_positions": per_layer_kept,
    }

    with open(output_path, "w") as f:
        json.dump(mask_data, f)

    print(f"Mask exported to {output_path}")
    return per_layer_kept


def main():
    parser = argparse.ArgumentParser(
        description="Convert full KV cache + mask → sparse KV file (SPRV format)")
    parser.add_argument("--full-kv", required=True, help="Path to full KV cache file")
    parser.add_argument("--mask", required=True,
                        help="Path to mask file (.json or .pt)")
    parser.add_argument("--output", required=True, help="Output sparse KV file path")
    parser.add_argument("--n-layers", type=int, default=None,
                        help="Number of layers (auto-detected from mask)")
    args = parser.parse_args()

    # Load mask
    if args.mask.endswith(".json"):
        per_layer_kept = load_mask_json(args.mask)
    elif args.mask.endswith(".pt") or args.mask.endswith(".pth"):
        per_layer_kept = load_mask_pt(args.mask)
    else:
        print(f"ERROR: Unsupported mask format: {args.mask}", file=sys.stderr)
        sys.exit(1)

    n_layers = len(per_layer_kept)
    print(f"Mask loaded: {n_layers} layers")

    # Read full KV cache
    print(f"Reading full KV cache: {args.full_kv}")
    full_data = read_full_kv_cache(args.full_kv)
    print(f"  Size: {len(full_data):,} bytes")

    # Parse full KV state
    full_kv = parse_full_kv_state(full_data, n_layers)

    # Validate positions in mask are valid
    valid_positions = set(full_kv["positions"])
    for li, kept in enumerate(per_layer_kept):
        invalid = [p for p in kept if p not in valid_positions]
        if invalid:
            print(f"WARNING: Layer {li} has {len(invalid)} invalid positions (not in full KV)")
            per_layer_kept[li] = [p for p in kept if p in valid_positions]

    # Write sparse KV
    write_sparse_kv(args.output, full_kv, per_layer_kept)


if __name__ == "__main__":
    main()
