#!/usr/bin/env python3
"""Configuration optimisée pour l'entraînement rapide d'un modèle DCGAN."""

from src.config import Settings

# Configuration optimisée pour un entraînement rapide mais efficace
class FastTrainingConfig(Settings):
    """Configuration pour un entraînement rapide."""
    
    # Paramètres d'entraînement optimisés
    epochs: int = 50  # Réduit pour un entraînement plus rapide
    batch_size: int = 16  # Réduit pour économiser la mémoire
    image_size: int = 128  # Réduit pour accélérer l'entraînement
    learning_rate: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    
    # Paramètres du modèle
    latent_dim: int = 100
    generator_features: int = 64
    discriminator_features: int = 64
    
    # Sauvegarde
    save_interval: int = 5  # Sauvegarder plus fréquemment
    
    # Dataset
    num_workers: int = 2  # Réduit pour éviter les problèmes de mémoire
    
    @property
    def dataset_path(self):
        return self.project_root / "Dataset" / "images" / "images"
    
    @property
    def artists_csv_path(self):
        return self.project_root / "Dataset" / "artists.csv"

if __name__ == "__main__":
    config = FastTrainingConfig()
    print(f"Configuration d'entraînement rapide:")
    print(f"- Époques: {config.epochs}")
    print(f"- Batch size: {config.batch_size}")
    print(f"- Taille d'image: {config.image_size}")
    print(f"- Learning rate: {config.learning_rate}")
    print(f"- Dataset path: {config.dataset_path}")
    print(f"- Models path: {config.models_path}")