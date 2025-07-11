"""Implémentation de CycleGAN pour la génération d'art."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional, List
import numpy as np
from loguru import logger

from src.models.base_gan import BaseGAN
from src.models.losses import CycleLoss, IdentityLoss, GANLoss


class ResidualBlock(nn.Module):
    """Bloc résiduel pour le générateur CycleGAN."""
    
    def __init__(self, channels: int, use_dropout: bool = False):
        super(ResidualBlock, self).__init__()
        
        layers = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True)
        ]
        
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        
        layers.extend([
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels)
        ])
        
        self.conv_block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class CycleGANGenerator(nn.Module):
    """Générateur CycleGAN avec architecture ResNet."""
    
    def __init__(self, 
                 input_channels: int = 3,
                 output_channels: int = 3,
                 ngf: int = 64,
                 n_residual_blocks: int = 9,
                 use_dropout: bool = False):
        super(CycleGANGenerator, self).__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.ngf = ngf
        self.n_residual_blocks = n_residual_blocks
        
        # Couche d'entrée
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, ngf, 7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True)
        ]
        
        # Couches de downsampling
        in_features = ngf
        out_features = in_features * 2
        for i in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2
        
        # Blocs résiduels
        for i in range(n_residual_blocks):
            model += [ResidualBlock(in_features, use_dropout)]
        
        # Couches d'upsampling
        out_features = in_features // 2
        for i in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2
        
        # Couche de sortie
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_channels, 7),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*model)
        
        # Initialisation des poids
        self.apply(self._init_weights)
        
        logger.info(f"CycleGANGenerator créé: {input_channels}->{output_channels}, {ngf} features, {n_residual_blocks} blocs")
    
    def _init_weights(self, m):
        """Initialise les poids du réseau."""
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.InstanceNorm2d):
            if m.weight is not None:
                nn.init.normal_(m.weight, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extrait les feature maps intermédiaires."""
        features = []
        for i, layer in enumerate(self.model):
            x = layer(x)
            if i in [3, 6, 9]:  # Après certaines couches clés
                features.append(x.clone())
        return features


class CycleGANDiscriminator(nn.Module):
    """Discriminateur PatchGAN pour CycleGAN."""
    
    def __init__(self, 
                 input_channels: int = 3,
                 ndf: int = 64,
                 n_layers: int = 3):
        super(CycleGANDiscriminator, self).__init__()
        
        self.input_channels = input_channels
        self.ndf = ndf
        self.n_layers = n_layers
        
        # Première couche (pas de normalisation)
        sequence = [
            nn.Conv2d(input_channels, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # Couches intermédiaires
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 4, stride=2, padding=1),
                nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # Avant-dernière couche
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 4, stride=1, padding=1),
            nn.InstanceNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # Dernière couche
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, 4, stride=1, padding=1)
        ]
        
        self.model = nn.Sequential(*sequence)
        
        # Initialisation des poids
        self.apply(self._init_weights)
        
        logger.info(f"CycleGANDiscriminator créé: {input_channels} canaux, {ndf} features, {n_layers} couches")
    
    def _init_weights(self, m):
        """Initialise les poids du réseau."""
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.InstanceNorm2d):
            if m.weight is not None:
                nn.init.normal_(m.weight, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ImageBuffer:
    """Buffer d'images pour stabiliser l'entraînement."""
    
    def __init__(self, buffer_size: int = 50):
        self.buffer_size = buffer_size
        self.buffer = []
    
    def push_and_pop(self, images: torch.Tensor) -> torch.Tensor:
        """Ajoute des images au buffer et retourne un mélange."""
        if self.buffer_size == 0:
            return images
        
        return_images = []
        for image in images:
            image = image.unsqueeze(0)
            if len(self.buffer) < self.buffer_size:
                self.buffer.append(image)
                return_images.append(image)
            else:
                if np.random.uniform() > 0.5:
                    # Retourner une image du buffer
                    i = np.random.randint(0, self.buffer_size)
                    tmp = self.buffer[i].clone()
                    self.buffer[i] = image
                    return_images.append(tmp)
                else:
                    # Retourner l'image actuelle
                    return_images.append(image)
        
        return torch.cat(return_images, 0)


class CycleGAN(BaseGAN):
    """Implémentation complète de CycleGAN."""
    
    def __init__(self,
                 input_channels: int = 3,
                 output_channels: int = 3,
                 ngf: int = 64,
                 ndf: int = 64,
                 n_residual_blocks: int = 9,
                 n_discriminator_layers: int = 3,
                 lambda_cycle: float = 10.0,
                 lambda_identity: float = 5.0,
                 use_identity_loss: bool = True,
                 buffer_size: int = 50,
                 device: str = 'cuda'):
        
        # Créer les générateurs
        generator_A2B = CycleGANGenerator(
            input_channels, output_channels, ngf, n_residual_blocks
        )
        generator_B2A = CycleGANGenerator(
            output_channels, input_channels, ngf, n_residual_blocks
        )
        
        # Créer les discriminateurs
        discriminator_A = CycleGANDiscriminator(input_channels, ndf, n_discriminator_layers)
        discriminator_B = CycleGANDiscriminator(output_channels, ndf, n_discriminator_layers)
        
        # Initialiser la classe de base avec le premier générateur
        super(CycleGAN, self).__init__(generator_A2B, discriminator_A, device)
        
        # Ajouter les composants supplémentaires
        self.generator_A2B = generator_A2B.to(device)
        self.generator_B2A = generator_B2A.to(device)
        self.discriminator_A = discriminator_A.to(device)
        self.discriminator_B = discriminator_B.to(device)
        
        # Fonctions de perte
        self.adversarial_loss = GANLoss('lsgan').to(device)
        self.cycle_loss = CycleLoss(lambda_cycle).to(device)
        self.identity_loss = IdentityLoss(lambda_identity).to(device) if use_identity_loss else None
        
        # Buffers d'images
        self.fake_A_buffer = ImageBuffer(buffer_size)
        self.fake_B_buffer = ImageBuffer(buffer_size)
        
        # Paramètres
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.use_identity_loss = use_identity_loss
        
        logger.info(f"CycleGAN créé avec lambda_cycle={lambda_cycle}, lambda_identity={lambda_identity}")
    
    def forward_generators(self, real_A: torch.Tensor, real_B: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass des générateurs."""
        # A -> B -> A
        fake_B = self.generator_A2B(real_A)
        rec_A = self.generator_B2A(fake_B)
        
        # B -> A -> B
        fake_A = self.generator_B2A(real_B)
        rec_B = self.generator_A2B(fake_A)
        
        results = {
            'fake_A': fake_A,
            'fake_B': fake_B,
            'rec_A': rec_A,
            'rec_B': rec_B
        }
        
        # Perte d'identité si activée
        if self.use_identity_loss:
            idt_A = self.generator_B2A(real_A)
            idt_B = self.generator_A2B(real_B)
            results['idt_A'] = idt_A
            results['idt_B'] = idt_B
        
        return results
    
    def compute_generator_loss(self, real_A: torch.Tensor, real_B: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Calcule la perte des générateurs."""
        # Forward pass
        gen_outputs = self.forward_generators(real_A, real_B)
        
        # Perte adversariale
        pred_fake_A = self.discriminator_A(gen_outputs['fake_A'])
        pred_fake_B = self.discriminator_B(gen_outputs['fake_B'])
        
        loss_adv_A = self.adversarial_loss(pred_fake_A, True)
        loss_adv_B = self.adversarial_loss(pred_fake_B, True)
        loss_adv = loss_adv_A + loss_adv_B
        
        # Perte de cycle
        loss_cycle_A = self.cycle_loss(real_A, gen_outputs['rec_A'])
        loss_cycle_B = self.cycle_loss(real_B, gen_outputs['rec_B'])
        loss_cycle = loss_cycle_A + loss_cycle_B
        
        # Perte totale
        total_loss = loss_adv + loss_cycle
        
        # Dictionnaire des pertes
        losses = {
            'G_adv_A': loss_adv_A.item(),
            'G_adv_B': loss_adv_B.item(),
            'G_cycle_A': loss_cycle_A.item(),
            'G_cycle_B': loss_cycle_B.item()
        }
        
        # Perte d'identité
        if self.use_identity_loss and 'idt_A' in gen_outputs:
            loss_idt_A = self.identity_loss(real_A, gen_outputs['idt_A'])
            loss_idt_B = self.identity_loss(real_B, gen_outputs['idt_B'])
            loss_idt = loss_idt_A + loss_idt_B
            total_loss += loss_idt
            
            losses['G_idt_A'] = loss_idt_A.item()
            losses['G_idt_B'] = loss_idt_B.item()
        
        return total_loss, losses
    
    def compute_discriminator_loss(self, real_A: torch.Tensor, real_B: torch.Tensor, 
                                 fake_A: torch.Tensor, fake_B: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Calcule la perte des discriminateurs."""
        # Utiliser les buffers
        fake_A_buffered = self.fake_A_buffer.push_and_pop(fake_A.detach())
        fake_B_buffered = self.fake_B_buffer.push_and_pop(fake_B.detach())
        
        # Discriminateur A
        pred_real_A = self.discriminator_A(real_A)
        pred_fake_A = self.discriminator_A(fake_A_buffered)
        
        loss_real_A = self.adversarial_loss(pred_real_A, True)
        loss_fake_A = self.adversarial_loss(pred_fake_A, False)
        loss_D_A = (loss_real_A + loss_fake_A) * 0.5
        
        # Discriminateur B
        pred_real_B = self.discriminator_B(real_B)
        pred_fake_B = self.discriminator_B(fake_B_buffered)
        
        loss_real_B = self.adversarial_loss(pred_real_B, True)
        loss_fake_B = self.adversarial_loss(pred_fake_B, False)
        loss_D_B = (loss_real_B + loss_fake_B) * 0.5
        
        # Perte totale
        total_loss = loss_D_A + loss_D_B
        
        losses = {
            'D_A_real': loss_real_A.item(),
            'D_A_fake': loss_fake_A.item(),
            'D_B_real': loss_real_B.item(),
            'D_B_fake': loss_fake_B.item()
        }
        
        return total_loss, losses
    
    def generate_samples(self, real_A: torch.Tensor, real_B: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Génère des échantillons pour visualisation."""
        with torch.no_grad():
            return self.forward_generators(real_A, real_B)
    
    def translate_A_to_B(self, images_A: torch.Tensor) -> torch.Tensor:
        """Traduit des images du domaine A vers B."""
        with torch.no_grad():
            return self.generator_A2B(images_A)
    
    def translate_B_to_A(self, images_B: torch.Tensor) -> torch.Tensor:
        """Traduit des images du domaine B vers A."""
        with torch.no_grad():
            return self.generator_B2A(images_B)
    
    def interpolate_styles(self, image_A: torch.Tensor, image_B: torch.Tensor, 
                          alpha: float = 0.5) -> torch.Tensor:
        """Interpole entre deux styles."""
        with torch.no_grad():
            # Encoder les images
            fake_B_from_A = self.generator_A2B(image_A)
            fake_A_from_B = self.generator_B2A(image_B)
            
            # Interpolation linéaire
            interpolated = alpha * fake_B_from_A + (1 - alpha) * fake_A_from_B
            
            return interpolated
    
    def get_model_info(self) -> Dict[str, any]:
        """Retourne les informations du modèle."""
        total_params = (
            sum(p.numel() for p in self.generator_A2B.parameters()) +
            sum(p.numel() for p in self.generator_B2A.parameters()) +
            sum(p.numel() for p in self.discriminator_A.parameters()) +
            sum(p.numel() for p in self.discriminator_B.parameters())
        )
        
        return {
            'model_type': 'CycleGAN',
            'total_parameters': total_params,
            'generator_A2B_params': sum(p.numel() for p in self.generator_A2B.parameters()),
            'generator_B2A_params': sum(p.numel() for p in self.generator_B2A.parameters()),
            'discriminator_A_params': sum(p.numel() for p in self.discriminator_A.parameters()),
            'discriminator_B_params': sum(p.numel() for p in self.discriminator_B.parameters()),
            'lambda_cycle': self.lambda_cycle,
            'lambda_identity': self.lambda_identity,
            'use_identity_loss': self.use_identity_loss
        }
    
    def save_model(self, filepath: str, epoch: int = 0, optimizer_states: dict = None):
        """Sauvegarde le modèle CycleGAN."""
        checkpoint = {
            'epoch': epoch,
            'generator_A2B_state_dict': self.generator_A2B.state_dict(),
            'generator_B2A_state_dict': self.generator_B2A.state_dict(),
            'discriminator_A_state_dict': self.discriminator_A.state_dict(),
            'discriminator_B_state_dict': self.discriminator_B.state_dict(),
            'model_config': {
                'input_channels': self.generator_A2B.input_channels,
                'output_channels': self.generator_A2B.output_channels,
                'ngf': self.generator_A2B.ngf,
                'ndf': self.discriminator_A.ndf,
                'n_residual_blocks': self.generator_A2B.n_residual_blocks,
                'n_discriminator_layers': self.discriminator_A.n_layers,
                'lambda_cycle': self.lambda_cycle,
                'lambda_identity': self.lambda_identity,
                'use_identity_loss': self.use_identity_loss
            }
        }
        
        if optimizer_states:
            checkpoint['optimizer_states'] = optimizer_states
        
        torch.save(checkpoint, filepath)
        logger.info(f"Modèle CycleGAN sauvegardé: {filepath}")
    
    def load_model(self, filepath: str, load_optimizers: bool = False):
        """Charge le modèle CycleGAN."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.generator_A2B.load_state_dict(checkpoint['generator_A2B_state_dict'])
        self.generator_B2A.load_state_dict(checkpoint['generator_B2A_state_dict'])
        self.discriminator_A.load_state_dict(checkpoint['discriminator_A_state_dict'])
        self.discriminator_B.load_state_dict(checkpoint['discriminator_B_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        optimizer_states = checkpoint.get('optimizer_states', None) if load_optimizers else None
        
        logger.info(f"Modèle CycleGAN chargé: {filepath}, époque {epoch}")
        
        return epoch, optimizer_states


if __name__ == "__main__":
    # Test de CycleGAN
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Créer le modèle
    cyclegan = CycleGAN(
        input_channels=3,
        output_channels=3,
        ngf=64,
        ndf=64,
        n_residual_blocks=6,  # Moins pour le test
        device=device
    )
    
    # Test avec des données factices
    batch_size = 2
    real_A = torch.randn(batch_size, 3, 256, 256, device=device)
    real_B = torch.randn(batch_size, 3, 256, 256, device=device)
    
    # Test des générateurs
    gen_outputs = cyclegan.forward_generators(real_A, real_B)
    print(f"Fake A shape: {gen_outputs['fake_A'].shape}")
    print(f"Fake B shape: {gen_outputs['fake_B'].shape}")
    
    # Test des pertes
    gen_loss, gen_losses = cyclegan.compute_generator_loss(real_A, real_B)
    disc_loss, disc_losses = cyclegan.compute_discriminator_loss(
        real_A, real_B, gen_outputs['fake_A'], gen_outputs['fake_B']
    )
    
    print(f"Generator loss: {gen_loss.item()}")
    print(f"Discriminator loss: {disc_loss.item()}")
    print(f"Model info: {cyclegan.get_model_info()}")
    
    logger.info("Test CycleGAN terminé avec succès")