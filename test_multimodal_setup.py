#!/usr/bin/env python3
"""
Quick test script to verify multimodal setup.
Tests that all components can be imported and initialized.
"""

import torch
import sys


def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")

    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not found")
        return False

    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError:
        print("✗ Transformers not found")
        return False

    try:
        import librosa
        print(f"✓ Librosa {librosa.__version__}")
    except ImportError:
        print("✗ Librosa not found")
        return False

    try:
        from llama.audio_encoder import AudioEncoder
        print("✓ AudioEncoder imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import AudioEncoder: {e}")
        return False

    try:
        from llama.multimodal_model import MultimodalLlama
        print("✓ MultimodalLlama imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import MultimodalLlama: {e}")
        return False

    return True


def test_audio_encoder():
    """Test AudioEncoder initialization."""
    print("\nTesting AudioEncoder initialization...")

    try:
        from llama.audio_encoder import AudioEncoder

        # Test with base model (smaller, faster download)
        print("Initializing Whisper base model...")
        encoder = AudioEncoder(
            whisper_model="openai/whisper-base",
            llama_dim=4096,
            freeze_whisper=True,
        )

        print(f"✓ AudioEncoder initialized")
        print(f"  - Whisper dim: {encoder.whisper_dim}")
        print(f"  - Llama dim: {encoder.llama_dim}")
        print(f"  - Projection: {encoder.whisper_dim} -> {encoder.llama_dim}")

        # Test forward pass with dummy input
        dummy_input = torch.randn(1, 80, 3000)  # [batch, mel_bins, time]
        with torch.no_grad():
            output = encoder(dummy_input)

        print(f"✓ Forward pass successful")
        print(f"  - Input shape: {dummy_input.shape}")
        print(f"  - Output shape: {output.shape}")

        return True

    except Exception as e:
        print(f"✗ AudioEncoder test failed: {e}")
        return False


def test_model_modification():
    """Test that Transformer accepts prefix_embeds."""
    print("\nTesting Transformer modification...")

    try:
        from llama.model import Transformer, ModelArgs

        # Create small test model
        args = ModelArgs(
            dim=512,
            n_layers=2,
            n_heads=8,
            vocab_size=1000,
            max_seq_len=128,
            max_batch_size=2,
        )

        model = Transformer(args)
        print("✓ Transformer initialized")

        # Test without prefix
        tokens = torch.randint(0, 1000, (2, 10))
        with torch.no_grad():
            output1 = model(tokens, start_pos=0)
        print(f"✓ Forward without prefix: output shape {output1.shape}")

        # Test with prefix
        prefix = torch.randn(2, 5, 512)  # [batch, prefix_len, dim]
        with torch.no_grad():
            output2 = model(tokens, start_pos=0, prefix_embeds=prefix)
        print(f"✓ Forward with prefix: output shape {output2.shape}")

        # Verify output shape includes prefix
        assert output2.shape[1] == output1.shape[1] + 5, "Prefix not properly added"
        print("✓ Prefix embeddings working correctly")

        return True

    except Exception as e:
        print(f"✗ Transformer test failed: {e}")
        return False


def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA...")

    if torch.cuda.is_available():
        print(f"✓ CUDA available")
        print(f"  - Device count: {torch.cuda.device_count()}")
        print(f"  - Current device: {torch.cuda.current_device()}")
        print(f"  - Device name: {torch.cuda.get_device_name(0)}")

        # Test memory
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  - Total memory: {total_mem:.1f} GB")

        if total_mem < 16:
            print("  ⚠ Warning: Less than 16GB VRAM. Consider using smaller batch size.")

        return True
    else:
        print("⚠ CUDA not available (will use CPU, training will be very slow)")
        return False


def main():
    """Run all tests."""
    print("=" * 80)
    print("Multimodal Llama Setup Test")
    print("=" * 80)

    results = []

    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("CUDA", test_cuda()))
    results.append(("AudioEncoder", test_audio_encoder()))
    results.append(("Transformer", test_model_modification()))

    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    all_passed = all(result[1] for result in results)

    if all_passed:
        print("\n✓ All tests passed! You're ready to train.")
        return 0
    else:
        print("\n✗ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
