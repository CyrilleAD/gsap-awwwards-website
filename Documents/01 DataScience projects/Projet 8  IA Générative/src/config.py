"""Configuration du projet IA Générative."""

import os
from pathlib import Path
from typing import List, Optional
try:
    from pydantic_settings import BaseSettings
    from pydantic import Field
except ImportError:
    from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Configuration de l'application."""
    
    # Chemins de base
    project_root: Path = Path(__file__).parent.parent
    dataset_path: Path = project_root / "Dataset"
    models_path: Path = project_root / "models"
    logs_path: Path = project_root / "logs"
    
    # Base de données
    database_url: str = Field(default="sqlite:///./art_generator.db")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)
    debug: bool = Field(default=True)
    
    # Dataset Configuration
    image_size: int = Field(default=256)
    batch_size: int = Field(default=32)
    num_workers: int = Field(default=4)
    
    # Training Configuration
    learning_rate: float = Field(default=0.0002)
    beta1: float = Field(default=0.5)
    beta2: float = Field(default=0.999)
    num_epochs: int = Field(default=200)
    epochs: int = Field(default=200)  # Alias pour num_epochs
    save_interval: int = Field(default=10)
    
    # Model Configuration
    latent_dim: int = Field(default=100)
    generator_features: int = Field(default=64)
    discriminator_features: int = Field(default=64)
    
    # Monitoring
    sentry_dsn: Optional[str] = Field(default=None)
    log_level: str = Field(default="INFO")
    
    # Storage
    model_save_path: Path = models_path / "saved"
    checkpoint_path: Path = models_path / "checkpoints"
    
    # Artists disponibles
    available_artists: List[str] = [
        "Vincent_van_Gogh", "Pablo_Picasso", "Claude_Monet", "Frida_Kahlo",
        "Salvador_Dali", "Leonardo_da_Vinci", "Michelangelo", "Raphael",
        "Rembrandt", "Caravaggio", "El_Greco", "Francisco_Goya",
        "Henri_Matisse", "Gustav_Klimt", "Edvard_Munch", "Paul_Cezanne",
        "Paul_Gauguin", "Edgar_Degas", "Pierre-Auguste_Renoir", "Joan_Miro",
        "Wassily_Kandinsky", "Jackson_Pollock", "Andy_Warhol", "Marc_Chagall",
        "Piet_Mondrian"
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Créer les dossiers nécessaires
        self.models_path.mkdir(exist_ok=True)
        self.model_save_path.mkdir(exist_ok=True)
        self.checkpoint_path.mkdir(exist_ok=True)
        self.logs_path.mkdir(exist_ok=True)
    
    @property
    def artists_csv_path(self) -> Path:
        """Retourne le chemin vers le fichier CSV des artistes."""
        return self.dataset_path / "artists.csv"


# Instance globale des settings
settings = Settings()


def get_artist_path(artist_name: str) -> Path:
    """Retourne le chemin vers les images d'un artiste."""
    return settings.dataset_path / "images" / "images" / artist_name


def get_resized_images_path() -> Path:
    """Retourne le chemin vers les images redimensionnées."""
    return settings.dataset_path / "resized" / "resized"


def get_artists_csv_path() -> Path:
    """Retourne le chemin vers le fichier CSV des artistes."""
    return settings.dataset_path / "artists.csv"