"""Implémentation DCGAN (Deep Convolutional GAN) pour la génération d'œuvres d'art."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from loguru import logger

from src.config import settings
from src.models.base_gan import BaseGAN
from src.models.losses import GANLoss


class DCGANGenerator(nn.Module):
    """Générateur DCGAN optimisé pour les images d'art."""
    
    def __init__(self, 
                 latent_dim: int = None,
                 output_channels: int = 3,
                 feature_maps: int = 64,
                 image_size: int = None):
        super(DCGANGenerator, self).__init__()
        
        self.latent_dim = latent_dim or settings.latent_dim
        self.output_channels = output_channels
        self.feature_maps = feature_maps
        self.image_size = image_size or settings.image_size
        
        # Calculer les dimensions pour les couches
        # Pour 64x64: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.init_size = 4
        
        # Projection du vecteur latent
        self.project = nn.Sequential(
            nn.Linear(self.latent_dim, feature_maps * 8 * self.init_size * self.init_size),
            nn.BatchNorm1d(feature_maps * 8 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        # Couches de déconvolution progressives
        self.deconv_layers = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(inplace=True),
            
            # 8x8 -> 16x16
            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(inplace=True),
            
            # 16x16 -> 32x32
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(inplace=True),
            
            # 32x32 -> 64x64
            nn.ConvTranspose2d(feature_maps, output_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
        
        # Initialisation des poids
        self.apply(self._weights_init)
    
    def _weights_init(self, m):
        """Initialisation des poids selon les recommandations DCGAN."""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass du générateur DCGAN."""
        # Projection linéaire
        out = self.project(z)
        
        # Reshape pour les déconvolutions
        out = out.view(out.size(0), self.feature_maps * 8, self.init_size, self.init_size)
        
        # Déconvolutions successives
        out = self.deconv_layers(out)
        
        return out


class DCGANDiscriminator(nn.Module):
    """Discriminateur DCGAN optimisé pour les images d'art."""
    
    def __init__(self, 
                 input_channels: int = 3,
                 feature_maps: int = 64,
                 image_size: int = None,
                 use_spectral_norm: bool = False):
        super(DCGANDiscriminator, self).__init__()
        
        self.input_channels = input_channels
        self.feature_maps = feature_maps
        self.image_size = image_size or settings.image_size
        self.use_spectral_norm = use_spectral_norm
        
        # Fonction de normalisation
        norm_fn = nn.utils.spectral_norm if use_spectral_norm else lambda x: x
        
        # Couches de convolution progressives
        self.conv_layers = nn.Sequential(
            # 64x64 -> 32x32
            norm_fn(nn.Conv2d(input_channels, feature_maps, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32x32 -> 16x16
            norm_fn(nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 -> 8x8
            norm_fn(nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8x8 -> 4x4
            norm_fn(nn.Conv2d(feature_maps * 4, feature_maps * 8, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(feature_maps * 8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Couche de classification finale
        self.classifier = nn.Sequential(
            norm_fn(nn.Conv2d(feature_maps * 8, 1, 4, 1, 0, bias=False)),
            nn.Sigmoid()
        )
        
        # Initialisation des poids
        self.apply(self._weights_init)
    
    def _weights_init(self, m):
        """Initialisation des poids selon les recommandations DCGAN."""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass du discriminateur DCGAN."""
        # Convolutions
        out = self.conv_layers(x)
        
        # Classification
        out = self.classifier(out)
        
        # Flatten
        out = out.view(out.size(0), -1)
        
        return out


class DCGAN(BaseGAN):
    """Modèle DCGAN complet pour la génération d'œuvres d'art."""
    
    def __init__(self, 
                 latent_dim: int = None,
                 feature_maps_g: int = 64,
                 feature_maps_d: int = 64,
                 image_size: int = None,
                 use_spectral_norm: bool = False,
                 device: str = None):
        
        self.feature_maps_g = feature_maps_g
        self.feature_maps_d = feature_maps_d
        self.use_spectral_norm = use_spectral_norm
        
        # Créer les modèles DCGAN
        generator = DCGANGenerator(
            latent_dim=latent_dim,
            feature_maps=feature_maps_g,
            image_size=image_size
        )
        
        discriminator = DCGANDiscriminator(
            feature_maps=feature_maps_d,
            image_size=image_size,
            use_spectral_norm=use_spectral_norm
        )
        
        # Initialiser la classe parent
        super(DCGAN, self).__init__(
            generator=generator,
            discriminator=discriminator,
            latent_dim=latent_dim,
            device=device
        )
        
        # Initialiser la fonction de perte adversariale
        self.adversarial_loss = GANLoss(loss_type='bce')
        if device:
            self.adversarial_loss = self.adversarial_loss.to(device)
        
        logger.info(f"DCGAN initialisé - Feature maps G: {feature_maps_g}, D: {feature_maps_d}")
    
    def interpolate_latent(self, z1: torch.Tensor, z2: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """Interpole entre deux vecteurs latents pour créer une transition."""
        alphas = torch.linspace(0, 1, steps, device=self.device).view(-1, 1)
        
        # Interpolation linéaire
        interpolated = []
        for alpha in alphas:
            z_interp = alpha * z2 + (1 - alpha) * z1
            interpolated.append(z_interp)
        
        return torch.cat(interpolated, dim=0)
    
    def generate_interpolation_sequence(self, num_sequences: int = 1, steps: int = 10) -> torch.Tensor:
        """Génère une séquence d'images interpolées."""
        self.generator.eval()
        
        sequences = []
        with torch.no_grad():
            for _ in range(num_sequences):
                # Générer deux points aléatoires
                z1 = self.generate_noise(1)
                z2 = self.generate_noise(1)
                
                # Interpoler
                z_interp = self.interpolate_latent(z1, z2, steps)
                
                # Générer les images
                images = self.generator(z_interp)
                sequences.append(images)
        
        return torch.cat(sequences, dim=0)
    
    def generate_style_mixing(self, num_images: int = 4, mixing_layers: list = None) -> torch.Tensor:
        """Génère des images avec mélange de styles (style mixing)."""
        if mixing_layers is None:
            mixing_layers = [0, 1, 2]  # Couches à mélanger
        
        self.generator.eval()
        
        with torch.no_grad():
            # Générer deux ensembles de vecteurs latents
            z1 = self.generate_noise(num_images)
            z2 = self.generate_noise(num_images)
            
            # Pour une implémentation simple, on mélange les vecteurs latents
            # Dans une implémentation plus avancée, on mélangerait au niveau des features
            alpha = torch.rand(num_images, 1, device=self.device)
            z_mixed = alpha * z1 + (1 - alpha) * z2
            
            # Générer les images mélangées
            mixed_images = self.generator(z_mixed)
        
        return mixed_images
    
    def compute_gradient_penalty(self, real_images: torch.Tensor, fake_images: torch.Tensor) -> torch.Tensor:
        """Calcule la pénalité de gradient pour WGAN-GP."""
        batch_size = real_images.size(0)
        
        # Générer des points d'interpolation aléatoires
        alpha = torch.rand(batch_size, 1, 1, 1, device=self.device)
        alpha = alpha.expand_as(real_images)
        
        # Interpoler entre vraies et fausses images
        interpolated = alpha * real_images + (1 - alpha) * fake_images
        interpolated.requires_grad_(True)
        
        # Calculer les prédictions du discriminateur
        disc_interpolated = self.discriminator(interpolated)
        
        # Calculer les gradients
        gradients = torch.autograd.grad(
            outputs=disc_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(disc_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Calculer la norme des gradients
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        
        # Pénalité de gradient
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        
        return gradient_penalty
    
    def get_feature_maps(self, images: torch.Tensor, layer_idx: int = -2) -> torch.Tensor:
        """Extrait les feature maps d'une couche spécifique du discriminateur."""
        self.discriminator.eval()
        
        # Hook pour capturer les features
        features = []
        
        def hook_fn(module, input, output):
            features.append(output)
        
        # Enregistrer le hook
        layers = list(self.discriminator.conv_layers.children())
        if layer_idx < len(layers):
            handle = layers[layer_idx].register_forward_hook(hook_fn)
        
        # Forward pass
        with torch.no_grad():
            _ = self.discriminator(images)
        
        # Nettoyer le hook
        if 'handle' in locals():
            handle.remove()
        
        return features[0] if features else None
    
    def analyze_generated_diversity(self, num_samples: int = 100) -> dict:
        """Analyse la diversité des images générées."""
        self.generator.eval()
        
        with torch.no_grad():
            # Générer des échantillons
            noise = self.generate_noise(num_samples)
            generated_images = self.generator(noise)
            
            # Calculer des statistiques de diversité
            # Variance pixel par pixel
            pixel_variance = torch.var(generated_images, dim=0).mean().item()
            
            # Distance moyenne entre images
            distances = []
            for i in range(min(20, num_samples)):
                for j in range(i+1, min(20, num_samples)):
                    dist = F.mse_loss(generated_images[i], generated_images[j]).item()
                    distances.append(dist)
            
            avg_distance = sum(distances) / len(distances) if distances else 0
            
            return {
                'pixel_variance': pixel_variance,
                'average_pairwise_distance': avg_distance,
                'num_samples': num_samples
            }


if __name__ == "__main__":
    # Test du DCGAN
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Créer le modèle
    dcgan = DCGAN(device=device)
    
    # Afficher les informations
    info = dcgan.get_model_info()
    print(f"DCGAN Info: {info}")
    
    # Test de génération
    generated = dcgan.generate_images(4)
    print(f"Images générées: {generated.shape}")
    
    # Test d'interpolation
    interpolated = dcgan.generate_interpolation_sequence(num_sequences=1, steps=5)
    print(f"Séquence interpolée: {interpolated.shape}")
    
    # Test de mélange de styles
    mixed = dcgan.generate_style_mixing(num_images=2)
    print(f"Images mélangées: {mixed.shape}")
    
    # Analyse de diversité
    diversity = dcgan.analyze_generated_diversity(num_samples=10)
    print(f"Analyse de diversité: {diversity}")