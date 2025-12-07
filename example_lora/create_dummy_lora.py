#!/usr/bin/env python3
"""
Create a dummy LoRA adapter GGUF file for testing purposes.
This creates a minimal LoRA file with near-zero weights that won't significantly change model behavior.
"""

import sys
import struct
from pathlib import Path

# Add gguf-py to path
sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))
import gguf
import numpy as np


def read_model_info(model_path: str):
    """Read model architecture info from base model GGUF file."""
    try:
        reader = gguf.GGUFReader(model_path)
        
        # Extract key architecture parameters using field.contents()
        metadata = {}
        for name, field in reader.fields.items():
            try:
                metadata[name] = field.contents()
            except Exception:
                # Skip fields that can't be read as simple values
                pass
        
        # Get architecture type
        arch = metadata.get('general.architecture', 'llama')
        
        # Get important dimensions (try both llama and qwen2 prefixes)
        n_layers = metadata.get(f'{arch}.block_count', metadata.get('llama.block_count', 32))
        n_embd = metadata.get(f'{arch}.embedding_length', metadata.get('llama.embedding_length', 4096))
        n_head = metadata.get(f'{arch}.attention.head_count', metadata.get('llama.attention.head_count', 32))
        n_head_kv = metadata.get(f'{arch}.attention.head_count_kv', metadata.get('llama.attention.head_count_kv', 8))
        n_ff = metadata.get(f'{arch}.feed_forward_length', metadata.get('llama.feed_forward_length', 14336))
        
        print(f"Model info from {Path(model_path).name}:")
        print(f"  Architecture: {arch}")
        print(f"  Layers: {n_layers}")
        print(f"  Embedding dim: {n_embd}")
        print(f"  Attention heads: {n_head}")
        print(f"  KV heads: {n_head_kv}")
        print(f"  Feed-forward dim: {n_ff}")
        
        return {
            'arch': arch,
            'n_layers': n_layers,
            'n_embd': n_embd,
            'n_head': n_head,
            'n_head_kv': n_head_kv,
            'n_ff': n_ff,
        }
    except Exception as e:
        print(f"Warning: Could not read model file: {e}")
        print("Using default LLaMA3-8B dimensions")
        return {
            'arch': 'llama',
            'n_layers': 32,
            'n_embd': 4096,
            'n_head': 32,
            'n_head_kv': 8,
            'n_ff': 14336,
        }


def create_dummy_lora(output_path: str, rank: int = 8, alpha: int = 16, model_path: str = None, n_lora_layers: int = 1):
    """
    Create a minimal dummy LoRA adapter file.
    
    Args:
        output_path: Path where to save the dummy LoRA file
        rank: LoRA rank (default: 8)
        alpha: LoRA alpha parameter (default: 16)
        model_path: Path to base model to read dimensions from (optional)
        n_lora_layers: Number of layers to add LoRA to (default: 1, max: total model layers)
    """
    
    print(f"Creating dummy LoRA adapter: {output_path}")
    print(f"  Rank: {rank}")
    print(f"  Alpha: {alpha}")
    print(f"  Layers: {n_lora_layers}")
    
    # Read model info if provided
    if model_path:
        model_info = read_model_info(model_path)
        arch = model_info['arch']
        hidden_size = model_info['n_embd']
        n_layers = model_info['n_layers']
        n_head = model_info['n_head']
        n_head_kv = model_info['n_head_kv']
        n_ff = model_info['n_ff']
        n_lora_layers = min(n_lora_layers, n_layers)
    else:
        arch = 'llama'
        hidden_size = 4096  # default for LLaMA3-8B
        n_layers = 32
        n_head = 32
        n_head_kv = 8
        n_ff = 14336
        n_lora_layers = min(n_lora_layers, n_layers)
    
    # Calculate dimensions for different components
    # GQA (Grouped Query Attention): KV heads can be fewer than Q heads
    kv_size = hidden_size * n_head_kv // n_head  # Size for attn_k and attn_v
    
    # Initialize GGUF writer
    writer = gguf.GGUFWriter(output_path, arch=arch)
    
    # Add LoRA metadata
    writer.add_string("general.type", "adapter")
    writer.add_string("general.architecture", arch)
    writer.add_string("general.name", "Dummy Test LoRA")
    writer.add_string("general.description", f"Minimal LoRA adapter for testing (hidden_size={hidden_size}, kv_size={kv_size})")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(alpha))
    writer.add_uint32("adapter.lora.r", rank)
    writer.add_string("adapter.lora.task_name", "dummy_test_lora")
    writer.add_string("adapter.lora.prompt_prefix", "")
    
    # Component dimensions: (input_dim, output_dim)
    component_dims = {
        "attn_q": (hidden_size, hidden_size),
        "attn_k": (hidden_size, kv_size),
        "attn_v": (hidden_size, kv_size),
        "attn_output": (hidden_size, hidden_size),
        "ffn_gate": (hidden_size, n_ff),
        "ffn_up": (hidden_size, n_ff),
        "ffn_down": (n_ff, hidden_size),
    }
    
    # All components including FFN (now with correct dimensions)
    components = [
        "attn_q",        # Query projection
        "attn_k",        # Key projection (GQA-aware)
        "attn_v",        # Value projection (GQA-aware)
        "attn_output",   # Attention output projection
        # "ffn_gate",      # FFN gate projection
        # "ffn_up",        # FFN up projection
        # "ffn_down",      # FFN down projection
    ]
    
    # LoRA A: (rank, input_dim) - projects down
    # LoRA B: (output_dim, rank) - projects up
    # Very small values so they don't affect inference much
    
    total_tensors = 0
    for layer_idx in range(n_lora_layers):
        for component in components:
            in_dim, out_dim = component_dims[component]
            
            lora_a_data = np.random.randn(rank, in_dim).astype(np.float32) * 0.001
            lora_b_data = np.random.randn(out_dim, rank).astype(np.float32) * 0.001
            
            tensor_name_a = f"blk.{layer_idx}.{component}.weight.lora_a"
            tensor_name_b = f"blk.{layer_idx}.{component}.weight.lora_b"
            
            writer.add_tensor(tensor_name_a, lora_a_data)
            writer.add_tensor(tensor_name_b, lora_b_data)
            total_tensors += 2
    
    print(f"  Added {total_tensors} tensors ({n_lora_layers} layers × {len(components)} components × 2)")
    
    # Write the file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    
    file_size = Path(output_path).stat().st_size
    print(f"\n✓ Dummy LoRA created successfully!")
    print(f"  File: {output_path}")
    print(f"  Size: {file_size / 1024:.2f} KB")
    print(f"\nYou can now test with:")
    print(f"  ./example-lora -m <model.gguf> -l {output_path}")


def create_empty_lora(output_path: str, rank: int = 8, alpha: int = 16, model_path: str = None, n_lora_layers: int = 1):
    """
    Create a truly empty LoRA (all zeros) that will have no effect on the model.
    
    Args:
        output_path: Path where to save the empty LoRA file
        rank: LoRA rank (default: 8)
        alpha: LoRA alpha parameter (default: 16)
        model_path: Path to base model to read dimensions from (optional)
        n_lora_layers: Number of layers to add LoRA to (default: 1)
    """
    
    print(f"Creating empty LoRA adapter (all zeros): {output_path}")
    print(f"  Rank: {rank}")
    print(f"  Alpha: {alpha}")
    print(f"  Layers: {n_lora_layers}")
    
    # Read model info if provided
    if model_path:
        model_info = read_model_info(model_path)
        arch = model_info['arch']
        hidden_size = model_info['n_embd']
        n_layers = model_info['n_layers']
        n_head = model_info['n_head']
        n_head_kv = model_info['n_head_kv']
        n_ff = model_info['n_ff']
        n_lora_layers = min(n_lora_layers, n_layers)
    else:
        arch = 'llama'
        hidden_size = 4096  # default for LLaMA3-8B
        n_head = 32
        n_head_kv = 8
        n_ff = 14336
        n_lora_layers = min(n_lora_layers, 32)
    
    # Calculate dimensions for different components
    # GQA (Grouped Query Attention): KV heads can be fewer than Q heads
    kv_size = hidden_size * n_head_kv // n_head  # Size for attn_k and attn_v
    
    # Initialize GGUF writer
    writer = gguf.GGUFWriter(output_path, arch=arch)
    
    # Add LoRA metadata
    writer.add_string("general.type", "adapter")
    writer.add_string("general.architecture", arch)
    writer.add_string("general.name", "Empty Test LoRA")
    writer.add_string("general.description", f"Zero-weight LoRA adapter for testing (hidden_size={hidden_size}, kv_size={kv_size}, n_ff={n_ff})")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(alpha))
    writer.add_uint32("adapter.lora.r", rank)
    writer.add_string("adapter.lora.task_name", "empty_test_lora")
    writer.add_string("adapter.lora.prompt_prefix", "")
    
    # Component dimensions: (input_dim, output_dim)
    component_dims = {
        "attn_q": (hidden_size, hidden_size),
        "attn_k": (hidden_size, kv_size),
        "attn_v": (hidden_size, kv_size),
        "attn_output": (hidden_size, hidden_size),
        "ffn_gate": (hidden_size, n_ff),
        "ffn_up": (hidden_size, n_ff),
        "ffn_down": (n_ff, hidden_size),
    }
    
    # All components including FFN (now with correct dimensions)
    components = [
        "attn_q",        # Query projection
        "attn_k",        # Key projection (GQA-aware)
        "attn_v",        # Value projection (GQA-aware)
        "attn_output",   # Attention output projection
        # "ffn_gate",      # FFN gate projection
        # "ffn_up",        # FFN up projection
        # "ffn_down",      # FFN down projection
    ]
    
    total_tensors = 0
    for layer_idx in range(n_lora_layers):
        for component in components:
            in_dim, out_dim = component_dims[component]
            
            # All zeros - this will have absolutely no effect on the model
            # LoRA: W' = W + (B @ A) * (alpha / r)
            # A: (rank, in_dim), B: (out_dim, rank)
            lora_a_data = np.zeros((rank, in_dim), dtype=np.float32)
            lora_b_data = np.zeros((out_dim, rank), dtype=np.float32)
            
            tensor_name_a = f"blk.{layer_idx}.{component}.weight.lora_a"
            tensor_name_b = f"blk.{layer_idx}.{component}.weight.lora_b"
            
            writer.add_tensor(tensor_name_a, lora_a_data)
            writer.add_tensor(tensor_name_b, lora_b_data)
            total_tensors += 2
    
    print(f"  Added {total_tensors} zero tensors ({n_lora_layers} layers × {len(components)} components × 2)")
    
    # Write the file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    
    file_size = Path(output_path).stat().st_size
    print(f"\n✓ Empty LoRA created successfully!")
    print(f"  File: {output_path}")
    print(f"  Size: {file_size / 1024:.2f} KB")
    print(f"\nThis LoRA has all-zero weights and will not change model output.")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create dummy LoRA adapters for testing")
    parser.add_argument("-o", "--output", default="dummy_lora.gguf", 
                       help="Output file path (default: dummy_lora.gguf)")
    parser.add_argument("-m", "--model", type=str, default=None,
                       help="Base model GGUF file to read dimensions from (optional)")
    parser.add_argument("-r", "--rank", type=int, default=8,
                       help="LoRA rank (default: 8)")
    parser.add_argument("-a", "--alpha", type=int, default=16,
                       help="LoRA alpha (default: 16)")
    parser.add_argument("-l", "--layers", type=int, default=1,
                       help="Number of layers to add LoRA to (default: 1)")
    parser.add_argument("--empty", action="store_true",
                       help="Create empty LoRA with all-zero weights")
    
    args = parser.parse_args()
    
    if args.empty:
        create_empty_lora(args.output, args.rank, args.alpha, args.model, args.layers)
    else:
        create_dummy_lora(args.output, args.rank, args.alpha, args.model, args.layers)
