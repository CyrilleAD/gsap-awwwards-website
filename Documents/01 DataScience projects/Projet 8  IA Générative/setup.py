#!/usr/bin/env python3
"""
Setup script for the GAN project.
This script helps configure the environment and prepare the project for use.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import argparse
from typing import List, Optional

class ProjectSetup:
    """Setup manager for the GAN project."""
    
    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path.cwd()
        self.venv_path = self.project_root / "venv"
        
    def create_directories(self) -> bool:
        """Create necessary project directories."""
        print("Creating project directories...")
        
        directories = [
            "models",
            "logs",
            "outputs",
            "outputs/images",
            "outputs/checkpoints",
            "outputs/metrics",
            "demo_outputs"
        ]
        
        try:
            for directory in directories:
                dir_path = self.project_root / directory
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"✓ Created directory: {directory}")
            return True
        except Exception as e:
            print(f"✗ Failed to create directories: {e}")
            return False
    
    def create_virtual_environment(self) -> bool:
        """Create a Python virtual environment."""
        print("Creating virtual environment...")
        
        try:
            if self.venv_path.exists():
                print(f"Virtual environment already exists at {self.venv_path}")
                return True
            
            subprocess.run([
                sys.executable, "-m", "venv", str(self.venv_path)
            ], check=True)
            
            print(f"✓ Virtual environment created at {self.venv_path}")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to create virtual environment: {e}")
            return False
    
    def get_pip_command(self) -> List[str]:
        """Get the pip command for the current environment."""
        if os.name == 'nt':  # Windows
            if self.venv_path.exists():
                return [str(self.venv_path / "Scripts" / "pip.exe")]
            else:
                return [sys.executable, "-m", "pip"]
        else:  # Unix-like
            if self.venv_path.exists():
                return [str(self.venv_path / "bin" / "pip")]
            else:
                return [sys.executable, "-m", "pip"]
    
    def install_dependencies(self, gpu: bool = True) -> bool:
        """Install project dependencies."""
        print("Installing dependencies...")
        
        requirements_file = self.project_root / "requirements.txt"
        if not requirements_file.exists():
            print(f"✗ Requirements file not found: {requirements_file}")
            return False
        
        try:
            pip_cmd = self.get_pip_command()
            
            # Upgrade pip first
            subprocess.run(
                pip_cmd + ["install", "--upgrade", "pip"], 
                check=True
            )
            
            # Install PyTorch with appropriate CUDA support
            if gpu and self.check_cuda_availability():
                print("Installing PyTorch with CUDA support...")
                subprocess.run(
                    pip_cmd + [
                        "install", "torch", "torchvision", "torchaudio", 
                        "--index-url", "https://download.pytorch.org/whl/cu118"
                    ], 
                    check=True
                )
            else:
                print("Installing PyTorch CPU version...")
                subprocess.run(
                    pip_cmd + ["install", "torch", "torchvision", "torchaudio"], 
                    check=True
                )
            
            # Install other requirements
            subprocess.run(
                pip_cmd + ["install", "-r", str(requirements_file)], 
                check=True
            )
            
            print("✓ Dependencies installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install dependencies: {e}")
            return False
    
    def check_cuda_availability(self) -> bool:
        """Check if CUDA is available on the system."""
        try:
            result = subprocess.run(
                ["nvidia-smi"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def create_env_file(self) -> bool:
        """Create .env file from .env.example."""
        print("Setting up environment file...")
        
        env_example = self.project_root / ".env.example"
        env_file = self.project_root / ".env"
        
        if not env_example.exists():
            print(f"✗ .env.example file not found")
            return False
        
        if env_file.exists():
            print("✓ .env file already exists")
            return True
        
        try:
            shutil.copy2(env_example, env_file)
            print("✓ Created .env file from .env.example")
            print("  Please review and modify .env file as needed")
            return True
        except Exception as e:
            print(f"✗ Failed to create .env file: {e}")
            return False
    
    def validate_dataset(self) -> bool:
        """Validate dataset structure."""
        print("Validating dataset structure...")
        
        dataset_path = self.project_root / "Dataset"
        
        if not dataset_path.exists():
            print(f"⚠ Dataset directory not found: {dataset_path}")
            print("  Please ensure your dataset is placed in the Dataset directory")
            return False
        
        # Check for resized images
        resized_path = dataset_path / "resized" / "resized"
        if resized_path.exists():
            image_files = list(resized_path.glob("*.jpg")) + list(resized_path.glob("*.png"))
            if image_files:
                print(f"✓ Found {len(image_files)} resized images")
                return True
        
        # Check for original images
        images_path = dataset_path / "images" / "images"
        if images_path.exists():
            artist_dirs = [d for d in images_path.iterdir() if d.is_dir()]
            if artist_dirs:
                print(f"✓ Found {len(artist_dirs)} artist directories")
                print("  Note: You may want to resize images for faster training")
                return True
        
        print("✗ No valid dataset structure found")
        return False
    
    def run_installation_test(self) -> bool:
        """Run the installation test script."""
        print("Running installation test...")
        
        test_script = self.project_root / "test_installation.py"
        if not test_script.exists():
            print(f"✗ Test script not found: {test_script}")
            return False
        
        try:
            python_cmd = sys.executable
            if self.venv_path.exists():
                if os.name == 'nt':  # Windows
                    python_cmd = str(self.venv_path / "Scripts" / "python.exe")
                else:  # Unix-like
                    python_cmd = str(self.venv_path / "bin" / "python")
            
            result = subprocess.run(
                [python_cmd, str(test_script)], 
                cwd=str(self.project_root)
            )
            
            return result.returncode == 0
            
        except Exception as e:
            print(f"✗ Failed to run installation test: {e}")
            return False
    
    def print_next_steps(self):
        """Print next steps for the user."""
        print("\n" + "=" * 50)
        print("SETUP COMPLETE - NEXT STEPS")
        print("=" * 50)
        
        if self.venv_path.exists():
            if os.name == 'nt':  # Windows
                activate_cmd = f"{self.venv_path}\\Scripts\\activate"
            else:  # Unix-like
                activate_cmd = f"source {self.venv_path}/bin/activate"
            
            print(f"1. Activate virtual environment:")
            print(f"   {activate_cmd}")
        
        print(f"\n2. Test the installation:")
        print(f"   python test_installation.py")
        
        print(f"\n3. Run the demo:")
        print(f"   python demo.py")
        
        print(f"\n4. Start training a model:")
        print(f"   python train.py --model dcgan --epochs 10")
        
        print(f"\n5. Launch the API server:")
        print(f"   python run_api.py")
        
        print(f"\n6. Review and modify configuration:")
        print(f"   Edit .env file for your specific settings")
        
        print(f"\nFor more information, see README.md")

def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup GAN project environment")
    parser.add_argument("--no-venv", action="store_true", 
                       help="Skip virtual environment creation")
    parser.add_argument("--no-gpu", action="store_true", 
                       help="Install CPU-only PyTorch")
    parser.add_argument("--skip-test", action="store_true", 
                       help="Skip installation test")
    
    args = parser.parse_args()
    
    print("🚀 GAN Project Setup")
    print("=" * 50)
    
    setup = ProjectSetup()
    
    success_count = 0
    total_steps = 6
    
    # Step 1: Create directories
    if setup.create_directories():
        success_count += 1
    
    # Step 2: Create virtual environment
    if not args.no_venv:
        if setup.create_virtual_environment():
            success_count += 1
    else:
        print("Skipping virtual environment creation")
        success_count += 1
    
    # Step 3: Install dependencies
    if setup.install_dependencies(gpu=not args.no_gpu):
        success_count += 1
    
    # Step 4: Create .env file
    if setup.create_env_file():
        success_count += 1
    
    # Step 5: Validate dataset
    if setup.validate_dataset():
        success_count += 1
    
    # Step 6: Run installation test
    if not args.skip_test:
        if setup.run_installation_test():
            success_count += 1
    else:
        print("Skipping installation test")
        success_count += 1
    
    # Print results
    print(f"\nSetup completed: {success_count}/{total_steps} steps successful")
    
    if success_count == total_steps:
        print("🎉 Setup completed successfully!")
        setup.print_next_steps()
        return 0
    else:
        print("⚠ Setup completed with some issues. Please review the output above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)