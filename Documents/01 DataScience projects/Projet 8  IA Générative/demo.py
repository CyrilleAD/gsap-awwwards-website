#!/usr/bin/env python3
"""
Demo script for the GAN project.
This script demonstrates basic functionality including model creation,
training setup, and image generation.
"""

import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse
from PIL import Image

# Add src to path
import sys
sys.path.append('src')

from src.models.dcgan import DCGANGenerator, DCGANDiscriminator
from src.data.dataset import ArtDataset
from src.training.utils import set_seed, get_device

def create_sample_images(generator, device, num_images=16, latent_dim=100):
    """Generate sample images using the generator."""
    generator.eval()
    with torch.no_grad():
        # Generate random noise
        noise = torch.randn(num_images, latent_dim, 1, 1, device=device)
        
        # Generate fake images
        fake_images = generator(noise)
        
        # Denormalize images (from [-1, 1] to [0, 1])
        fake_images = (fake_images + 1) / 2
        
        return fake_images

def save_image_grid(images, filename, nrow=4):
    """Save a grid of images."""
    grid = vutils.make_grid(images, nrow=nrow, padding=2, normalize=False)
    
    # Convert to PIL Image
    grid_np = grid.cpu().numpy().transpose(1, 2, 0)
    grid_np = (grid_np * 255).astype(np.uint8)
    
    # Save image
    Image.fromarray(grid_np).save(filename)
    print(f"Saved image grid to {filename}")

def plot_training_progress(losses_g, losses_d, save_path=None):
    """Plot training losses."""
    plt.figure(figsize=(10, 5))
    plt.plot(losses_g, label='Generator Loss')
    plt.plot(losses_d, label='Discriminator Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved training plot to {save_path}")
    else:
        plt.show()

def demo_model_creation():
    """Demonstrate model creation and basic operations."""
    print("\n=== Model Creation Demo ===")
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Model parameters
    latent_dim = 100
    img_channels = 3
    img_size = 64
    features_g = 64
    features_d = 64
    
    # Create models
    print("Creating DCGAN models...")
    generator = DCGANGenerator(latent_dim, img_channels, features_g).to(device)
    discriminator = DCGANDiscriminator(img_channels, features_d).to(device)
    
    # Print model info
    total_params_g = sum(p.numel() for p in generator.parameters())
    total_params_d = sum(p.numel() for p in discriminator.parameters())
    
    print(f"Generator parameters: {total_params_g:,}")
    print(f"Discriminator parameters: {total_params_d:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 4
    
    # Generator test
    noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
    fake_images = generator(noise)
    print(f"Generator output shape: {fake_images.shape}")
    
    # Discriminator test
    disc_real = discriminator(fake_images)
    print(f"Discriminator output shape: {disc_real.shape}")
    
    print("✓ Model creation and forward pass successful!")
    
    return generator, discriminator, device

def demo_dataset_loading():
    """Demonstrate dataset loading."""
    print("\n=== Dataset Loading Demo ===")
    
    dataset_path = Path("Dataset/resized/resized")
    
    if not dataset_path.exists():
        print(f"⚠ Dataset path {dataset_path} not found")
        print("Please ensure the dataset is properly set up")
        return None
    
    # Create transforms
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    try:
        # Create dataset
        dataset = ArtDataset(dataset_path, transform=transform)
        print(f"Dataset loaded with {len(dataset)} images")
        
        # Create dataloader
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=16, shuffle=True, num_workers=2
        )
        
        # Get a sample batch
        sample_batch = next(iter(dataloader))
        print(f"Sample batch shape: {sample_batch.shape}")
        
        print("✓ Dataset loading successful!")
        return dataloader
        
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        return None

def demo_image_generation(generator, device, output_dir="demo_outputs"):
    """Demonstrate image generation."""
    print("\n=== Image Generation Demo ===")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Generate images with random weights
    print("Generating images with random weights...")
    fake_images = create_sample_images(generator, device, num_images=16)
    
    # Save image grid
    save_image_grid(
        fake_images, 
        output_path / "random_generation.png", 
        nrow=4
    )
    
    # Generate images with fixed seed for reproducibility
    print("Generating images with fixed seed...")
    set_seed(42)
    fake_images_fixed = create_sample_images(generator, device, num_images=16)
    
    save_image_grid(
        fake_images_fixed, 
        output_path / "fixed_seed_generation.png", 
        nrow=4
    )
    
    print("✓ Image generation demo completed!")

def demo_training_simulation():
    """Simulate a few training steps to demonstrate the training loop."""
    print("\n=== Training Simulation Demo ===")
    
    # This is a simplified simulation - not actual training
    print("Simulating training progress...")
    
    # Simulate some loss values
    iterations = 100
    losses_g = []
    losses_d = []
    
    for i in range(iterations):
        # Simulate decreasing losses with some noise
        g_loss = 2.0 * np.exp(-i/50) + 0.1 * np.random.randn()
        d_loss = 1.5 * np.exp(-i/40) + 0.1 * np.random.randn()
        
        losses_g.append(max(0, g_loss))
        losses_d.append(max(0, d_loss))
    
    # Plot training progress
    output_path = Path("demo_outputs")
    output_path.mkdir(exist_ok=True)
    
    plot_training_progress(
        losses_g, 
        losses_d, 
        save_path=output_path / "training_simulation.png"
    )
    
    print("✓ Training simulation completed!")

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="GAN Project Demo")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="demo_outputs", 
                       help="Output directory for demo results")
    parser.add_argument("--skip-dataset", action="store_true", 
                       help="Skip dataset loading demo")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("🎨 GAN Project Demo")
    print("=" * 50)
    
    try:
        # Demo 1: Model Creation
        generator, discriminator, device = demo_model_creation()
        
        # Demo 2: Dataset Loading (optional)
        if not args.skip_dataset:
            dataloader = demo_dataset_loading()
        
        # Demo 3: Image Generation
        demo_image_generation(generator, device, args.output_dir)
        
        # Demo 4: Training Simulation
        demo_training_simulation()
        
        print("\n🎉 Demo completed successfully!")
        print(f"Check the '{args.output_dir}' directory for generated outputs.")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)