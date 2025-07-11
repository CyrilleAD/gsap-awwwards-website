"""Modèles GAN de base pour la génération d'œuvres d'art."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from loguru import logger

from src.config import settings


class Generator(nn.Module):
    """Générateur de base pour GAN."""
    
    def __init__(self, 
                 latent_dim: int = None,
                 output_channels: int = 3,
                 feature_maps: int = 64,
                 image_size: int = None):
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim or settings.latent_dim
        self.output_channels = output_channels
        self.feature_maps = feature_maps
        self.image_size = image_size or settings.image_size
        
        # Calculer la taille initiale basée sur l'image finale
        self.init_size = self.image_size // 4  # 64x64 -> 16x16
        
        # Couche linéaire initiale
        self.fc = nn.Sequential(
            nn.Linear(self.latent_dim, feature_maps * 2 * self.init_size * self.init_size),
            nn.BatchNorm1d(feature_maps * 2 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        # Couches de déconvolution
        self.conv_blocks = nn.Sequential(
            # 16x16 -> 32x32
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(inplace=True),
            
            # 32x32 -> 64x64
            nn.ConvTranspose2d(feature_maps, feature_maps // 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps // 2),
            nn.ReLU(inplace=True),
            
            # 64x64 -> output_channels
            nn.Conv2d(feature_maps // 2, output_channels, 3, 1, 1),
            nn.Tanh()
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass du générateur."""
        # Transformation linéaire
        out = self.fc(z)
        
        # Reshape pour les convolutions
        out = out.view(out.size(0), self.feature_maps * 2, self.init_size, self.init_size)
        
        # Déconvolutions
        out = self.conv_blocks(out)
        
        return out


class Discriminator(nn.Module):
    """Discriminateur de base pour GAN."""
    
    def __init__(self, 
                 input_channels: int = 3,
                 feature_maps: int = 64,
                 image_size: int = None):
        super(Discriminator, self).__init__()
        
        self.input_channels = input_channels
        self.feature_maps = feature_maps
        self.image_size = image_size or settings.image_size
        
        # Couches de convolution
        self.conv_blocks = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(input_channels, feature_maps, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32x32 -> 16x16
            nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 -> 8x8
            nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8x8 -> 4x4
            nn.Conv2d(feature_maps * 4, feature_maps * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Calculer la taille après convolutions
        conv_output_size = self.image_size // 16  # 64 -> 4
        
        # Couche de classification
        self.classifier = nn.Sequential(
            nn.Conv2d(feature_maps * 8, 1, conv_output_size, 1, 0, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass du discriminateur."""
        # Convolutions
        out = self.conv_blocks(x)
        
        # Classification
        out = self.classifier(out)
        
        # Flatten
        out = out.view(out.size(0), -1)
        
        return out


class BaseGAN(nn.Module):
    """Classe de base pour les modèles GAN."""
    
    def __init__(self, 
                 generator: nn.Module = None,
                 discriminator: nn.Module = None,
                 latent_dim: int = None,
                 device: str = None):
        super(BaseGAN, self).__init__()
        
        self.latent_dim = latent_dim or settings.latent_dim
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialiser les modèles
        self.generator = generator or Generator(latent_dim=self.latent_dim)
        self.discriminator = discriminator or Discriminator()
        
        # Déplacer vers le device
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        
        # Initialiser les poids
        self.generator.apply(self._weights_init)
        self.discriminator.apply(self._weights_init)
        
        logger.info(f"BaseGAN initialisé sur {self.device}")
    
    def _weights_init(self, m):
        """Initialisation des poids."""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def generate_noise(self, batch_size: int) -> torch.Tensor:
        """Génère du bruit aléatoire pour le générateur."""
        return torch.randn(batch_size, self.latent_dim, device=self.device)
    
    def generate_images(self, num_images: int = 1) -> torch.Tensor:
        """Génère des images avec le générateur."""
        self.generator.eval()
        with torch.no_grad():
            noise = self.generate_noise(num_images)
            fake_images = self.generator(noise)
        return fake_images
    
    def discriminate(self, images: torch.Tensor) -> torch.Tensor:
        """Évalue des images avec le discriminateur."""
        self.discriminator.eval()
        with torch.no_grad():
            predictions = self.discriminator(images)
        return predictions
    
    def get_generator_parameters(self):
        """Retourne les paramètres du générateur."""
        return self.generator.parameters()
    
    def get_discriminator_parameters(self):
        """Retourne les paramètres du discriminateur."""
        return self.discriminator.parameters()
    
    def set_train_mode(self):
        """Met les modèles en mode entraînement."""
        self.generator.train()
        self.discriminator.train()
    
    def set_eval_mode(self):
        """Met les modèles en mode évaluation."""
        self.generator.eval()
        self.discriminator.eval()
    
    def save_models(self, save_dir: str, epoch: int = None):
        """Sauvegarde les modèles."""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        suffix = f"_epoch_{epoch}" if epoch is not None else ""
        
        # Sauvegarder le générateur
        gen_path = os.path.join(save_dir, f"generator{suffix}.pth")
        torch.save({
            'model_state_dict': self.generator.state_dict(),
            'latent_dim': self.latent_dim,
            'epoch': epoch
        }, gen_path)
        
        # Sauvegarder le discriminateur
        disc_path = os.path.join(save_dir, f"discriminator{suffix}.pth")
        torch.save({
            'model_state_dict': self.discriminator.state_dict(),
            'epoch': epoch
        }, disc_path)
        
        logger.info(f"Modèles sauvegardés dans {save_dir}")
    
    def load_models(self, save_dir: str, epoch: int = None):
        """Charge les modèles sauvegardés."""
        import os
        
        suffix = f"_epoch_{epoch}" if epoch is not None else ""
        
        # Charger le générateur
        gen_path = os.path.join(save_dir, f"generator{suffix}.pth")
        if os.path.exists(gen_path):
            checkpoint = torch.load(gen_path, map_location=self.device)
            self.generator.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Générateur chargé depuis {gen_path}")
        
        # Charger le discriminateur
        disc_path = os.path.join(save_dir, f"discriminator{suffix}.pth")
        if os.path.exists(disc_path):
            checkpoint = torch.load(disc_path, map_location=self.device)
            self.discriminator.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Discriminateur chargé depuis {disc_path}")
    
    def count_parameters(self) -> Tuple[int, int]:
        """Compte le nombre de paramètres des modèles."""
        gen_params = sum(p.numel() for p in self.generator.parameters() if p.requires_grad)
        disc_params = sum(p.numel() for p in self.discriminator.parameters() if p.requires_grad)
        
        logger.info(f"Paramètres - Générateur: {gen_params:,}, Discriminateur: {disc_params:,}")
        return gen_params, disc_params
    
    def get_model_info(self) -> dict:
        """Retourne les informations sur les modèles."""
        gen_params, disc_params = self.count_parameters()
        
        return {
            'generator_params': gen_params,
            'discriminator_params': disc_params,
            'total_params': gen_params + disc_params,
            'latent_dim': self.latent_dim,
            'device': self.device,
            'generator_type': self.generator.__class__.__name__,
            'discriminator_type': self.discriminator.__class__.__name__
        }


if __name__ == "__main__":
    # Test des modèles
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test du générateur
    generator = Generator()
    noise = torch.randn(4, settings.latent_dim)
    fake_images = generator(noise)
    print(f"Générateur - Input: {noise.shape}, Output: {fake_images.shape}")
    
    # Test du discriminateur
    discriminator = Discriminator()
    predictions = discriminator(fake_images)
    print(f"Discriminateur - Input: {fake_images.shape}, Output: {predictions.shape}")
    
    # Test du GAN complet
    gan = BaseGAN()
    info = gan.get_model_info()
    print(f"GAN Info: {info}")
    
    # Test de génération
    generated = gan.generate_images(2)
    print(f"Images générées: {generated.shape}")