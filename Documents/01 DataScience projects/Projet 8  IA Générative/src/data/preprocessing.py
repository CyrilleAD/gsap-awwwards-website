"""Module de préprocessing des images pour le projet IA Générative."""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torchvision.transforms as transforms
from typing import Tuple, List, Optional, Union
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
from loguru import logger

from ..config import settings


class ImagePreprocessor:
    """Préprocesseur d'images pour normaliser et redimensionner."""
    
    def __init__(self, target_size: Tuple[int, int] = None, normalize: bool = True):
        self.target_size = target_size or (settings.image_size, settings.image_size)
        self.normalize = normalize
        
        # Transformations de base
        self.basic_transforms = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.CenterCrop(self.target_size),
            transforms.ToTensor(),
        ])
        
        if self.normalize:
            # Normalisation ImageNet par défaut
            self.basic_transforms = transforms.Compose([
                self.basic_transforms,
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def preprocess_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> torch.Tensor:
        """Préprocesse une image unique."""
        try:
            # Charger l'image si c'est un chemin
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert('RGB')
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif not isinstance(image, Image.Image):
                raise ValueError(f"Type d'image non supporté: {type(image)}")
            
            # Appliquer les transformations
            tensor = self.basic_transforms(image)
            return tensor
            
        except Exception as e:
            logger.error(f"Erreur lors du préprocessing: {e}")
            raise
    
    def preprocess_batch(self, images: List[Union[str, Path, Image.Image]]) -> torch.Tensor:
        """Préprocesse un batch d'images."""
        processed_images = []
        
        for img in images:
            try:
                processed_img = self.preprocess_image(img)
                processed_images.append(processed_img)
            except Exception as e:
                logger.warning(f"Erreur lors du préprocessing de {img}: {e}")
                continue
        
        if not processed_images:
            raise ValueError("Aucune image n'a pu être préprocessée")
        
        return torch.stack(processed_images)
    
    def resize_and_save(self, input_path: Path, output_path: Path, 
                       quality: int = 95) -> bool:
        """Redimensionne et sauvegarde une image."""
        try:
            with Image.open(input_path) as img:
                # Convertir en RGB si nécessaire
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Redimensionner en gardant le ratio
                img.thumbnail(self.target_size, Image.Resampling.LANCZOS)
                
                # Créer une image carrée avec padding
                new_img = Image.new('RGB', self.target_size, (255, 255, 255))
                paste_x = (self.target_size[0] - img.width) // 2
                paste_y = (self.target_size[1] - img.height) // 2
                new_img.paste(img, (paste_x, paste_y))
                
                # Sauvegarder
                output_path.parent.mkdir(parents=True, exist_ok=True)
                new_img.save(output_path, 'JPEG', quality=quality)
                
                return True
                
        except Exception as e:
            logger.error(f"Erreur lors du redimensionnement de {input_path}: {e}")
            return False
    
    def batch_resize_directory(self, input_dir: Path, output_dir: Path) -> int:
        """Redimensionne toutes les images d'un dossier."""
        if not input_dir.exists():
            logger.error(f"Dossier d'entrée non trouvé: {input_dir}")
            return 0
        
        output_dir.mkdir(parents=True, exist_ok=True)
        processed_count = 0
        
        for img_path in input_dir.glob("*.jpg"):
            output_path = output_dir / img_path.name
            if self.resize_and_save(img_path, output_path):
                processed_count += 1
        
        logger.info(f"Redimensionnement terminé: {processed_count} images")
        return processed_count


class DataAugmentation:
    """Classe pour l'augmentation de données."""
    
    def __init__(self, image_size: int = None, augment_prob: float = 0.5):
        self.image_size = image_size or settings.image_size
        self.augment_prob = augment_prob
        
        # Augmentations avec Albumentations
        self.train_transforms = A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.3),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0)
            ], p=0.7),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=7, p=1.0),
                A.MedianBlur(blur_limit=7, p=1.0)
            ], p=0.3),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0)
            ], p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
            A.RandomCrop(height=int(self.image_size * 0.9), width=int(self.image_size * 0.9), p=0.3),
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Transformations pour la validation (sans augmentation)
        self.val_transforms = A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Transformations PyTorch alternatives
        self.pytorch_train_transforms = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def apply_train_transforms(self, image: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """Applique les transformations d'entraînement."""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        transformed = self.train_transforms(image=image)
        return transformed['image']
    
    def apply_val_transforms(self, image: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """Applique les transformations de validation."""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        transformed = self.val_transforms(image=image)
        return transformed['image']
    
    def apply_pytorch_transforms(self, image: Image.Image, training: bool = True) -> torch.Tensor:
        """Applique les transformations PyTorch."""
        if training:
            return self.pytorch_train_transforms(image)
        else:
            return self.val_transforms(image)
    
    def create_augmented_dataset(self, input_dir: Path, output_dir: Path, 
                               multiplier: int = 3) -> int:
        """Crée un dataset augmenté à partir d'images existantes."""
        if not input_dir.exists():
            logger.error(f"Dossier d'entrée non trouvé: {input_dir}")
            return 0
        
        output_dir.mkdir(parents=True, exist_ok=True)
        generated_count = 0
        
        for img_path in input_dir.glob("*.jpg"):
            try:
                # Charger l'image originale
                image = np.array(Image.open(img_path).convert('RGB'))
                
                # Générer des versions augmentées
                for i in range(multiplier):
                    # Appliquer les transformations (sans normalisation pour sauvegarder)
                    aug_transforms = A.Compose([
                        A.Resize(self.image_size, self.image_size),
                        A.HorizontalFlip(p=0.5),
                        A.RandomRotate90(p=0.3),
                        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
                        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5)
                    ])
                    
                    augmented = aug_transforms(image=image)
                    aug_image = Image.fromarray(augmented['image'])
                    
                    # Sauvegarder
                    output_name = f"{img_path.stem}_aug_{i}{img_path.suffix}"
                    output_path = output_dir / output_name
                    aug_image.save(output_path, 'JPEG', quality=95)
                    generated_count += 1
                    
            except Exception as e:
                logger.warning(f"Erreur lors de l'augmentation de {img_path}: {e}")
                continue
        
        logger.info(f"Augmentation terminée: {generated_count} images générées")
        return generated_count
    
    def preview_augmentations(self, image_path: Path, num_samples: int = 4) -> List[np.ndarray]:
        """Génère un aperçu des augmentations pour une image."""
        try:
            image = np.array(Image.open(image_path).convert('RGB'))
            samples = []
            
            # Image originale redimensionnée
            original = A.Resize(self.image_size, self.image_size)(image=image)['image']
            samples.append(original)
            
            # Générer des échantillons augmentés
            for _ in range(num_samples - 1):
                augmented = self.train_transforms(image=image)['image']
                # Dénormaliser pour l'affichage
                if isinstance(augmented, torch.Tensor):
                    augmented = augmented.permute(1, 2, 0).numpy()
                    # Dénormalisation ImageNet
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    augmented = (augmented * std + mean) * 255
                    augmented = np.clip(augmented, 0, 255).astype(np.uint8)
                
                samples.append(augmented)
            
            return samples
            
        except Exception as e:
            logger.error(f"Erreur lors de la génération d'aperçu: {e}")
            return []


def create_preprocessing_pipeline(image_size: int = None, 
                                normalize: bool = True,
                                augment: bool = False) -> Union[ImagePreprocessor, DataAugmentation]:
    """Crée un pipeline de préprocessing selon les besoins."""
    image_size = image_size or settings.image_size
    
    if augment:
        return DataAugmentation(image_size=image_size)
    else:
        return ImagePreprocessor(target_size=(image_size, image_size), normalize=normalize)


if __name__ == "__main__":
    # Test du préprocesseur
    preprocessor = ImagePreprocessor()
    augmenter = DataAugmentation()
    
    logger.info("Modules de préprocessing initialisés avec succès")