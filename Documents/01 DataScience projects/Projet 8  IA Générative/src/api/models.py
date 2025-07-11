"""Modèles Pydantic pour l'API GAN."""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any, Union
from enum import Enum
import torch
import torch.nn as nn
from pathlib import Path
from loguru import logger
import json
import base64
from datetime import datetime

from ..models import DCGAN, CycleGAN, BaseGAN
from ..models.utils import load_model


class ModelType(str, Enum):
    """Types de modèles GAN supportés."""
    DCGAN = "dcgan"
    CYCLEGAN = "cyclegan"
    BASE_GAN = "base_gan"


class ImageFormat(str, Enum):
    """Formats d'image supportés."""
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"


class GenerationRequest(BaseModel):
    """Requête de génération d'images."""
    model_name: str = Field(..., description="Nom du modèle à utiliser")
    num_images: int = Field(1, ge=1, le=16, description="Nombre d'images à générer")
    seed: Optional[int] = Field(None, description="Graine aléatoire pour la reproductibilité")
    latent_vector: Optional[List[float]] = Field(None, description="Vecteur latent personnalisé")
    temperature: float = Field(1.0, ge=0.1, le=2.0, description="Température pour la génération")
    format: ImageFormat = Field(ImageFormat.PNG, description="Format de sortie")
    quality: int = Field(95, ge=1, le=100, description="Qualité JPEG (si applicable)")
    
    @validator('latent_vector')
    def validate_latent_vector(cls, v):
        if v is not None and len(v) == 0:
            raise ValueError("Le vecteur latent ne peut pas être vide")
        return v


class InterpolationRequest(BaseModel):
    """Requête d'interpolation dans l'espace latent."""
    model_name: str = Field(..., description="Nom du modèle à utiliser")
    start_vector: Optional[List[float]] = Field(None, description="Vecteur de départ")
    end_vector: Optional[List[float]] = Field(None, description="Vecteur d'arrivée")
    start_seed: Optional[int] = Field(None, description="Graine pour le vecteur de départ")
    end_seed: Optional[int] = Field(None, description="Graine pour le vecteur d'arrivée")
    steps: int = Field(10, ge=2, le=50, description="Nombre d'étapes d'interpolation")
    interpolation_type: str = Field("linear", description="Type d'interpolation (linear, spherical)")
    format: ImageFormat = Field(ImageFormat.PNG, description="Format de sortie")
    
    @validator('interpolation_type')
    def validate_interpolation_type(cls, v):
        if v not in ['linear', 'spherical', 'slerp']:
            raise ValueError("Type d'interpolation non supporté")
        return v


class StyleTransferRequest(BaseModel):
    """Requête de transfert de style (CycleGAN)."""
    model_name: str = Field(..., description="Nom du modèle CycleGAN")
    image_data: str = Field(..., description="Image encodée en base64")
    direction: str = Field("A2B", description="Direction du transfert (A2B ou B2A)")
    format: ImageFormat = Field(ImageFormat.PNG, description="Format de sortie")
    
    @validator('direction')
    def validate_direction(cls, v):
        if v not in ['A2B', 'B2A']:
            raise ValueError("Direction doit être A2B ou B2A")
        return v


class GeneratedImage(BaseModel):
    """Image générée."""
    image_data: str = Field(..., description="Image encodée en base64")
    format: ImageFormat = Field(..., description="Format de l'image")
    seed: Optional[int] = Field(None, description="Graine utilisée")
    latent_vector: Optional[List[float]] = Field(None, description="Vecteur latent utilisé")
    generation_time: float = Field(..., description="Temps de génération en secondes")


class GenerationResponse(BaseModel):
    """Réponse de génération d'images."""
    success: bool = Field(..., description="Succès de l'opération")
    images: List[GeneratedImage] = Field(..., description="Images générées")
    model_name: str = Field(..., description="Nom du modèle utilisé")
    total_time: float = Field(..., description="Temps total en secondes")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Métadonnées supplémentaires")


class InterpolationResponse(BaseModel):
    """Réponse d'interpolation."""
    success: bool = Field(..., description="Succès de l'opération")
    images: List[GeneratedImage] = Field(..., description="Images interpolées")
    model_name: str = Field(..., description="Nom du modèle utilisé")
    steps: int = Field(..., description="Nombre d'étapes")
    interpolation_type: str = Field(..., description="Type d'interpolation")
    total_time: float = Field(..., description="Temps total en secondes")


class ModelInfo(BaseModel):
    """Informations sur un modèle."""
    name: str = Field(..., description="Nom du modèle")
    type: ModelType = Field(..., description="Type du modèle")
    description: str = Field(..., description="Description du modèle")
    parameters: int = Field(..., description="Nombre de paramètres")
    size_mb: float = Field(..., description="Taille en MB")
    input_shape: List[int] = Field(..., description="Forme d'entrée")
    output_shape: List[int] = Field(..., description="Forme de sortie")
    training_info: Dict[str, Any] = Field(default_factory=dict, description="Informations d'entraînement")
    capabilities: List[str] = Field(default_factory=list, description="Capacités du modèle")
    loaded: bool = Field(..., description="Modèle chargé en mémoire")
    last_used: Optional[datetime] = Field(None, description="Dernière utilisation")


class ModelsListResponse(BaseModel):
    """Réponse de liste des modèles."""
    models: List[ModelInfo] = Field(..., description="Liste des modèles")
    total_models: int = Field(..., description="Nombre total de modèles")
    loaded_models: int = Field(..., description="Nombre de modèles chargés")


class HealthResponse(BaseModel):
    """Réponse de santé de l'API."""
    status: str = Field(..., description="État de l'API")
    models_loaded: int = Field(..., description="Nombre de modèles chargés")
    gpu_available: bool = Field(..., description="GPU disponible")
    gpu_memory_used: Optional[float] = Field(None, description="Mémoire GPU utilisée (GB)")
    version: str = Field(..., description="Version de l'API")
    uptime: float = Field(..., description="Temps de fonctionnement en secondes")


class ErrorResponse(BaseModel):
    """Réponse d'erreur."""
    error: str = Field(..., description="Message d'erreur")
    detail: Optional[str] = Field(None, description="Détails de l'erreur")
    code: Optional[str] = Field(None, description="Code d'erreur")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")


class ModelManager:
    """Gestionnaire des modèles GAN."""
    
    def __init__(self, models_dir: str, device: str = 'cuda'):
        self.models_dir = Path(models_dir)
        self.device = device
        self.loaded_models: Dict[str, BaseGAN] = {}
        self.model_info: Dict[str, Dict[str, Any]] = {}
        self.last_used: Dict[str, datetime] = {}
        
        logger.info(f"ModelManager initialisé (device: {device})")
    
    async def load_available_models(self):
        """Charge tous les modèles disponibles."""
        if not self.models_dir.exists():
            logger.warning(f"Dossier des modèles non trouvé: {self.models_dir}")
            return
        
        # Rechercher les fichiers de modèles
        model_files = list(self.models_dir.glob("*.pth")) + list(self.models_dir.glob("*.pt"))
        
        for model_file in model_files:
            try:
                await self.load_model(model_file.stem)
            except Exception as e:
                logger.error(f"Erreur lors du chargement de {model_file}: {e}")
        
        logger.info(f"Modèles chargés: {list(self.loaded_models.keys())}")
    
    async def load_model(self, model_name: str) -> BaseGAN:
        """Charge un modèle spécifique.
        
        Args:
            model_name: Nom du modèle
        
        Returns:
            Modèle chargé
        """
        if model_name in self.loaded_models:
            self.last_used[model_name] = datetime.now()
            return self.loaded_models[model_name]
        
        # Chercher le fichier du modèle
        model_path = None
        for ext in ['.pth', '.pt']:
            potential_path = self.models_dir / f"{model_name}{ext}"
            if potential_path.exists():
                model_path = potential_path
                break
        
        if model_path is None:
            raise FileNotFoundError(f"Modèle non trouvé: {model_name}")
        
        # Charger le modèle
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Déterminer le type de modèle
            model_type = checkpoint.get('model_type', 'dcgan')
            
            if model_type == 'dcgan':
                model = DCGAN(
                    latent_dim=checkpoint.get('latent_dim', 100),
                    image_size=checkpoint.get('image_size', 64),
                    channels=checkpoint.get('channels', 3)
                )
            elif model_type == 'cyclegan':
                model = CycleGAN(
                    input_channels=checkpoint.get('input_channels', 3),
                    output_channels=checkpoint.get('output_channels', 3)
                )
            else:
                raise ValueError(f"Type de modèle non supporté: {model_type}")
            
            # Charger les poids
            if 'generator_state_dict' in checkpoint:
                model.generator.load_state_dict(checkpoint['generator_state_dict'])
            if 'discriminator_state_dict' in checkpoint:
                model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            
            model.to(self.device)
            model.eval()
            
            # Stocker le modèle et ses informations
            self.loaded_models[model_name] = model
            self.last_used[model_name] = datetime.now()
            
            # Calculer les informations du modèle
            total_params = sum(p.numel() for p in model.parameters())
            model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
            
            self.model_info[model_name] = {
                'type': model_type,
                'parameters': total_params,
                'size_mb': model_size,
                'training_info': checkpoint.get('training_info', {}),
                'capabilities': self._get_model_capabilities(model_type)
            }
            
            logger.info(f"Modèle chargé: {model_name} ({model_type})")
            return model
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement de {model_name}: {e}")
            raise
    
    def _get_model_capabilities(self, model_type: str) -> List[str]:
        """Obtient les capacités d'un type de modèle.
        
        Args:
            model_type: Type du modèle
        
        Returns:
            Liste des capacités
        """
        capabilities = {
            'dcgan': ['generation', 'interpolation', 'style_mixing'],
            'cyclegan': ['style_transfer', 'domain_translation'],
            'base_gan': ['generation']
        }
        
        return capabilities.get(model_type, ['generation'])
    
    def get_model(self, model_name: str) -> BaseGAN:
        """Obtient un modèle chargé.
        
        Args:
            model_name: Nom du modèle
        
        Returns:
            Modèle
        
        Raises:
            KeyError: Si le modèle n'est pas chargé
        """
        if model_name not in self.loaded_models:
            raise KeyError(f"Modèle non chargé: {model_name}")
        
        self.last_used[model_name] = datetime.now()
        return self.loaded_models[model_name]
    
    def get_model_info(self, model_name: str) -> ModelInfo:
        """Obtient les informations d'un modèle.
        
        Args:
            model_name: Nom du modèle
        
        Returns:
            Informations du modèle
        """
        if model_name not in self.model_info:
            raise KeyError(f"Informations du modèle non trouvées: {model_name}")
        
        info = self.model_info[model_name]
        
        return ModelInfo(
            name=model_name,
            type=ModelType(info['type']),
            description=f"Modèle {info['type'].upper()} pour la génération d'art",
            parameters=info['parameters'],
            size_mb=info['size_mb'],
            input_shape=[info.get('latent_dim', 100)] if info['type'] == 'dcgan' else [3, 256, 256],
            output_shape=[3, 64, 64],  # Ajuster selon le modèle
            training_info=info['training_info'],
            capabilities=info['capabilities'],
            loaded=model_name in self.loaded_models,
            last_used=self.last_used.get(model_name)
        )
    
    def list_models(self) -> ModelsListResponse:
        """Liste tous les modèles disponibles.
        
        Returns:
            Liste des modèles
        """
        models = []
        
        # Modèles chargés
        for model_name in self.loaded_models.keys():
            models.append(self.get_model_info(model_name))
        
        # Modèles disponibles mais non chargés
        if self.models_dir.exists():
            for model_file in self.models_dir.glob("*.pth"):
                model_name = model_file.stem
                if model_name not in self.loaded_models:
                    # Créer des informations basiques
                    models.append(ModelInfo(
                        name=model_name,
                        type=ModelType.DCGAN,  # Par défaut
                        description=f"Modèle {model_name}",
                        parameters=0,
                        size_mb=model_file.stat().st_size / 1024 / 1024,
                        input_shape=[100],
                        output_shape=[3, 64, 64],
                        loaded=False
                    ))
        
        return ModelsListResponse(
            models=models,
            total_models=len(models),
            loaded_models=len(self.loaded_models)
        )
    
    def unload_model(self, model_name: str):
        """Décharge un modèle de la mémoire.
        
        Args:
            model_name: Nom du modèle
        """
        if model_name in self.loaded_models:
            del self.loaded_models[model_name]
            if model_name in self.last_used:
                del self.last_used[model_name]
            
            # Nettoyer la mémoire GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info(f"Modèle déchargé: {model_name}")
    
    def cleanup(self):
        """Nettoie tous les modèles chargés."""
        model_names = list(self.loaded_models.keys())
        for model_name in model_names:
            self.unload_model(model_name)
        
        logger.info("Tous les modèles ont été déchargés")


if __name__ == "__main__":
    # Test du ModelManager
    import asyncio
    
    async def test_manager():
        manager = ModelManager("models", "cpu")
        await manager.load_available_models()
        
        models_list = manager.list_models()
        logger.info(f"Modèles trouvés: {models_list.total_models}")
    
    asyncio.run(test_manager())