"""Module de gestion du dataset d'œuvres d'art."""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Union
from loguru import logger
import random

from ..config import settings, get_artists_csv_path, get_resized_images_path
from .preprocessing import ImagePreprocessor, DataAugmentation


class ArtDataset(Dataset):
    """Dataset pour les œuvres d'art."""
    
    def __init__(self, 
                 data_dir: Path = None,
                 artists_csv: Path = None,
                 transform=None,
                 target_artists: List[str] = None,
                 min_images_per_artist: int = 10,
                 max_images_per_artist: int = None,
                 use_resized: bool = True):
        """
        Args:
            data_dir: Répertoire contenant les images
            artists_csv: Chemin vers le fichier CSV des artistes
            transform: Transformations à appliquer aux images
            target_artists: Liste des artistes à inclure (None = tous)
            min_images_per_artist: Nombre minimum d'images par artiste
            max_images_per_artist: Nombre maximum d'images par artiste
            use_resized: Utiliser les images redimensionnées si disponibles
        """
        self.data_dir = data_dir or settings.dataset_path
        self.artists_csv = artists_csv or get_artists_csv_path()
        self.transform = transform
        self.target_artists = target_artists
        self.min_images_per_artist = min_images_per_artist
        self.max_images_per_artist = max_images_per_artist
        self.use_resized = use_resized
        
        # Charger les données
        self.artists_df = self._load_artists_data()
        self.image_paths, self.labels, self.artist_to_idx = self._load_image_paths()
        self.idx_to_artist = {v: k for k, v in self.artist_to_idx.items()}
        
        logger.info(f"Dataset initialisé: {len(self.image_paths)} images, {len(self.artist_to_idx)} artistes")
    
    def _load_artists_data(self) -> pd.DataFrame:
        """Charge les données des artistes depuis le CSV."""
        try:
            df = pd.read_csv(self.artists_csv)
            if self.target_artists:
                # Filtrer par artistes spécifiés
                df = df[df['name'].isin(self.target_artists)]
            return df
        except Exception as e:
            logger.error(f"Erreur lors du chargement des données d'artistes: {e}")
            return pd.DataFrame()
    
    def _load_image_paths(self) -> Tuple[List[Path], List[int], Dict[str, int]]:
        """Charge les chemins des images et crée les labels."""
        image_paths = []
        labels = []
        artist_to_idx = {}
        current_idx = 0
        
        # Essayer d'abord les images redimensionnées
        if self.use_resized:
            resized_path = get_resized_images_path()
            if resized_path.exists():
                return self._load_from_resized_directory(resized_path)
        
        # Sinon, charger depuis les dossiers d'artistes
        images_base_path = self.data_dir / "images" / "images"
        if not images_base_path.exists():
            logger.error(f"Dossier d'images non trouvé: {images_base_path}")
            return [], [], {}
        
        for artist_folder in images_base_path.iterdir():
            if not artist_folder.is_dir():
                continue
            
            artist_name = artist_folder.name
            
            # Filtrer par artistes cibles si spécifié
            if self.target_artists and artist_name not in self.target_artists:
                continue
            
            # Collecter les images de cet artiste
            artist_images = list(artist_folder.glob("*.jpg"))
            
            # Filtrer par nombre minimum d'images
            if len(artist_images) < self.min_images_per_artist:
                logger.debug(f"Artiste {artist_name} ignoré: seulement {len(artist_images)} images")
                continue
            
            # Limiter le nombre d'images si spécifié
            if self.max_images_per_artist and len(artist_images) > self.max_images_per_artist:
                artist_images = random.sample(artist_images, self.max_images_per_artist)
            
            # Ajouter l'artiste à l'index
            if artist_name not in artist_to_idx:
                artist_to_idx[artist_name] = current_idx
                current_idx += 1
            
            # Ajouter les images et labels
            for img_path in artist_images:
                image_paths.append(img_path)
                labels.append(artist_to_idx[artist_name])
        
        logger.info(f"Chargé {len(image_paths)} images de {len(artist_to_idx)} artistes")
        return image_paths, labels, artist_to_idx
    
    def _load_from_resized_directory(self, resized_path: Path) -> Tuple[List[Path], List[int], Dict[str, int]]:
        """Charge les images depuis le dossier d'images redimensionnées."""
        image_paths = []
        labels = []
        artist_to_idx = {}
        artist_counts = {}
        current_idx = 0
        
        # Collecter toutes les images et extraire les noms d'artistes
        all_images = list(resized_path.glob("*.jpg"))
        
        # Grouper par artiste
        for img_path in all_images:
            # Extraire le nom de l'artiste du nom de fichier
            # Format attendu: Artiste_Name_image_number.jpg
            parts = img_path.stem.split("_")
            if len(parts) >= 2:
                artist_name = "_".join(parts[:-1])  # Tout sauf le dernier élément
            else:
                artist_name = parts[0]
            
            # Filtrer par artistes cibles si spécifié
            if self.target_artists and artist_name not in self.target_artists:
                continue
            
            # Compter les images par artiste
            if artist_name not in artist_counts:
                artist_counts[artist_name] = []
            artist_counts[artist_name].append(img_path)
        
        # Filtrer et organiser par artiste
        for artist_name, artist_images in artist_counts.items():
            # Filtrer par nombre minimum d'images
            if len(artist_images) < self.min_images_per_artist:
                logger.debug(f"Artiste {artist_name} ignoré: seulement {len(artist_images)} images")
                continue
            
            # Limiter le nombre d'images si spécifié
            if self.max_images_per_artist and len(artist_images) > self.max_images_per_artist:
                artist_images = random.sample(artist_images, self.max_images_per_artist)
            
            # Ajouter l'artiste à l'index
            if artist_name not in artist_to_idx:
                artist_to_idx[artist_name] = current_idx
                current_idx += 1
            
            # Ajouter les images et labels
            for img_path in artist_images:
                image_paths.append(img_path)
                labels.append(artist_to_idx[artist_name])
        
        logger.info(f"Chargé {len(image_paths)} images redimensionnées de {len(artist_to_idx)} artistes")
        return image_paths, labels, artist_to_idx
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Retourne une image et son label."""
        try:
            # Charger l'image
            img_path = self.image_paths[idx]
            image = Image.open(img_path).convert('RGB')
            
            # Appliquer les transformations
            if self.transform:
                if hasattr(self.transform, 'apply_train_transforms'):
                    # DataAugmentation object
                    image = self.transform.apply_train_transforms(image)
                else:
                    # Standard transforms
                    image = self.transform(image)
            else:
                # Transformation par défaut
                preprocessor = ImagePreprocessor()
                image = preprocessor.preprocess_image(image)
            
            label = self.labels[idx]
            return image, label
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement de l'image {idx}: {e}")
            # Retourner une image par défaut en cas d'erreur
            default_image = torch.zeros(3, settings.image_size, settings.image_size)
            return default_image, 0
    
    def get_artist_name(self, label: int) -> str:
        """Retourne le nom de l'artiste pour un label donné."""
        return self.idx_to_artist.get(label, "Unknown")
    
    def get_artist_label(self, artist_name: str) -> int:
        """Retourne le label pour un nom d'artiste donné."""
        return self.artist_to_idx.get(artist_name, -1)
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Retourne la distribution des classes (artistes)."""
        distribution = {}
        for label in self.labels:
            artist_name = self.get_artist_name(label)
            distribution[artist_name] = distribution.get(artist_name, 0) + 1
        return distribution
    
    def get_sample_images(self, num_samples: int = 5) -> List[Tuple[torch.Tensor, str]]:
        """Retourne un échantillon d'images avec les noms d'artistes."""
        samples = []
        indices = random.sample(range(len(self)), min(num_samples, len(self)))
        
        for idx in indices:
            image, label = self[idx]
            artist_name = self.get_artist_name(label)
            samples.append((image, artist_name))
        
        return samples


class UnlabeledArtDataset(Dataset):
    """Dataset pour les images d'art sans labels (pour GAN)."""
    
    def __init__(self, 
                 data_dir: Path = None,
                 transform=None,
                 use_resized: bool = True,
                 max_images: int = None):
        self.data_dir = data_dir or settings.dataset_path
        self.transform = transform
        self.use_resized = use_resized
        self.max_images = max_images
        
        self.image_paths = self._load_image_paths()
        
        logger.info(f"Dataset non-labelisé initialisé: {len(self.image_paths)} images")
    
    def _load_image_paths(self) -> List[Path]:
        """Charge tous les chemins d'images disponibles."""
        image_paths = []
        
        # Essayer d'abord les images redimensionnées
        if self.use_resized:
            resized_path = get_resized_images_path()
            if resized_path.exists():
                image_paths = list(resized_path.glob("*.jpg"))
                if image_paths:
                    if self.max_images and len(image_paths) > self.max_images:
                        image_paths = random.sample(image_paths, self.max_images)
                    return image_paths
        
        # Sinon, charger depuis les dossiers d'artistes
        images_base_path = self.data_dir / "images" / "images"
        if images_base_path.exists():
            for artist_folder in images_base_path.iterdir():
                if artist_folder.is_dir():
                    artist_images = list(artist_folder.glob("*.jpg"))
                    image_paths.extend(artist_images)
        
        if self.max_images and len(image_paths) > self.max_images:
            image_paths = random.sample(image_paths, self.max_images)
        
        return image_paths
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Retourne une image transformée."""
        try:
            img_path = self.image_paths[idx]
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                if hasattr(self.transform, 'apply_train_transforms'):
                    # DataAugmentation
                    image = self.transform.apply_train_transforms(image)
                elif hasattr(self.transform, 'preprocess_image'):
                    # ImagePreprocessor
                    image = self.transform.preprocess_image(image)
                else:
                    # Transform standard PyTorch
                    image = self.transform(image)
            else:
                preprocessor = ImagePreprocessor()
                image = preprocessor.preprocess_image(image)
            
            return image
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement de l'image {idx}: {e}")
            return torch.zeros(3, settings.image_size, settings.image_size)


def create_dataloader(dataset: Dataset, 
                     batch_size: int = None,
                     shuffle: bool = True,
                     num_workers: int = None,
                     pin_memory: bool = True) -> DataLoader:
    """Crée un DataLoader pour un dataset."""
    batch_size = batch_size or settings.batch_size
    num_workers = num_workers or settings.num_workers
    
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Important pour les GANs
    )


def create_train_val_dataloaders(dataset: ArtDataset,
                                train_ratio: float = 0.8,
                                batch_size: int = None,
                                num_workers: int = None) -> Tuple[DataLoader, DataLoader]:
    """Crée les DataLoaders d'entraînement et de validation."""
    # Diviser le dataset
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Créer les DataLoaders
    train_loader = create_dataloader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    val_loader = create_dataloader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    logger.info(f"DataLoaders créés: {len(train_dataset)} train, {len(val_dataset)} val")
    return train_loader, val_loader


def gan_collate_fn(batch):
    """Fonction collate personnalisée pour les GANs qui retourne directement les tensors."""
    return torch.stack(batch, dim=0)


def create_gan_dataloader(data_dir: Path = None,
                         batch_size: int = None,
                         augment: bool = True,
                         max_images: int = None) -> DataLoader:
    """Crée un DataLoader spécialement pour l'entraînement de GAN."""
    # Créer les transformations
    if augment:
        transform = DataAugmentation()
    else:
        transform = ImagePreprocessor()
    
    # Créer le dataset
    dataset = UnlabeledArtDataset(
        data_dir=data_dir,
        transform=transform,
        max_images=max_images
    )
    
    # Créer le DataLoader avec collate_fn personnalisée
    batch_size = batch_size or settings.batch_size
    num_workers = settings.num_workers
    
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=gan_collate_fn
    )


if __name__ == "__main__":
    # Test du dataset
    dataset = ArtDataset()
    print(f"Dataset size: {len(dataset)}")
    print(f"Artists: {list(dataset.artist_to_idx.keys())}")
    
    # Test du DataLoader
    dataloader = create_dataloader(dataset, batch_size=4)
    for batch_idx, (images, labels) in enumerate(dataloader):
        print(f"Batch {batch_idx}: {images.shape}, {labels.shape}")
        if batch_idx >= 2:
            break