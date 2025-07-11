"""Métriques pour l'évaluation des modèles GAN."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional, Union
from pathlib import Path
import scipy.linalg
from loguru import logger
from abc import ABC, abstractmethod

try:
    from torchvision.models import inception_v3
    from torchvision import transforms
    INCEPTION_AVAILABLE = True
except ImportError:
    INCEPTION_AVAILABLE = False
    logger.warning("Inception v3 non disponible pour les métriques")

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    logger.warning("LPIPS non disponible")

from ..models.utils import tensor_to_image


class GANMetric(ABC):
    """Classe de base pour les métriques GAN."""
    
    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.reset()
    
    @abstractmethod
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour la métrique avec de nouvelles images."""
        pass
    
    @abstractmethod
    def compute(self) -> float:
        """Calcule et retourne la métrique finale."""
        pass
    
    def reset(self):
        """Remet à zéro la métrique."""
        pass
    
    def __call__(self, real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
        """Interface callable pour calculer la métrique."""
        self.reset()
        self.update(real_images, fake_images)
        return self.compute()


class InceptionFeatureExtractor(nn.Module):
    """Extracteur de features Inception pour FID et IS."""
    
    def __init__(self, resize_input: bool = True, normalize_input: bool = True):
        super().__init__()
        
        if not INCEPTION_AVAILABLE:
            raise ImportError("torchvision requis pour InceptionFeatureExtractor")
        
        self.resize_input = resize_input
        self.normalize_input = normalize_input
        
        # Charger Inception v3 pré-entraîné
        self.inception = inception_v3(pretrained=True, transform_input=False)
        self.inception.eval()
        
        # Supprimer la couche de classification
        self.inception.fc = nn.Identity()
        
        # Transform pour redimensionner les images
        if resize_input:
            self.transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                std=[0.229, 0.224, 0.225])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extrait les features d'Inception."""
        # Assurer que les images sont dans [0, 1]
        if x.min() < 0:
            x = (x + 1) / 2  # De [-1, 1] à [0, 1]
        
        # Répéter les canaux si nécessaire (grayscale -> RGB)
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Appliquer les transformations
        if self.normalize_input:
            x = self.transform(x)
        
        # Extraire les features
        with torch.no_grad():
            features = self.inception(x)
        
        return features


class FIDScore(GANMetric):
    """Fréchet Inception Distance (FID)."""
    
    def __init__(self, device: str = 'cuda', batch_size: int = 50):
        super().__init__(device)
        
        self.batch_size = batch_size
        self.feature_extractor = InceptionFeatureExtractor().to(device)
        
        self.real_features = []
        self.fake_features = []
    
    def reset(self):
        """Remet à zéro les features accumulées."""
        self.real_features = []
        self.fake_features = []
    
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour avec de nouvelles images."""
        # Extraire les features par batch pour éviter les problèmes de mémoire
        real_features = self._extract_features_batched(real_images)
        fake_features = self._extract_features_batched(fake_images)
        
        self.real_features.append(real_features.cpu())
        self.fake_features.append(fake_features.cpu())
    
    def _extract_features_batched(self, images: torch.Tensor) -> torch.Tensor:
        """Extrait les features par batch."""
        features = []
        
        for i in range(0, images.size(0), self.batch_size):
            batch = images[i:i + self.batch_size].to(self.device)
            batch_features = self.feature_extractor(batch)
            features.append(batch_features)
        
        return torch.cat(features, dim=0)
    
    def compute(self) -> float:
        """Calcule le score FID."""
        if not self.real_features or not self.fake_features:
            logger.warning("Pas assez de données pour calculer FID")
            return float('inf')
        
        # Concaténer toutes les features
        real_features = torch.cat(self.real_features, dim=0).numpy()
        fake_features = torch.cat(self.fake_features, dim=0).numpy()
        
        # Calculer les statistiques
        mu_real = np.mean(real_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)
        
        mu_fake = np.mean(fake_features, axis=0)
        sigma_fake = np.cov(fake_features, rowvar=False)
        
        # Calculer FID
        fid = self._calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)
        
        return fid
    
    def _calculate_fid(self, mu1: np.ndarray, sigma1: np.ndarray, 
                      mu2: np.ndarray, sigma2: np.ndarray) -> float:
        """Calcule la distance FID entre deux distributions gaussiennes."""
        # Différence des moyennes
        diff = mu1 - mu2
        
        # Produit des matrices de covariance
        covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        # Vérifier si le résultat est réel
        if not np.isfinite(covmean).all():
            logger.warning("FID: matrice de covariance instable")
            offset = np.eye(sigma1.shape[0]) * 1e-6
            covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # Supprimer la partie imaginaire si elle est négligeable
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                logger.warning("FID: partie imaginaire importante détectée")
            covmean = covmean.real
        
        # Calculer FID
        fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
        
        return float(fid)


class InceptionScore(GANMetric):
    """Inception Score (IS)."""
    
    def __init__(self, device: str = 'cuda', batch_size: int = 50, splits: int = 10):
        super().__init__(device)
        
        self.batch_size = batch_size
        self.splits = splits
        
        # Charger Inception v3 avec classification
        self.inception = inception_v3(pretrained=True, transform_input=False).to(device)
        self.inception.eval()
        
        self.predictions = []
    
    def reset(self):
        """Remet à zéro les prédictions."""
        self.predictions = []
    
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour avec de nouvelles images (utilise seulement les fake)."""
        # IS ne nécessite que les images générées
        predictions = self._get_predictions(fake_images)
        self.predictions.append(predictions.cpu())
    
    def _get_predictions(self, images: torch.Tensor) -> torch.Tensor:
        """Obtient les prédictions d'Inception."""
        predictions = []
        
        for i in range(0, images.size(0), self.batch_size):
            batch = images[i:i + self.batch_size].to(self.device)
            
            # Préprocessing
            if batch.min() < 0:
                batch = (batch + 1) / 2  # De [-1, 1] à [0, 1]
            
            if batch.size(1) == 1:
                batch = batch.repeat(1, 3, 1, 1)
            
            # Redimensionner à 299x299
            batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
            
            # Normaliser
            batch = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])(batch)
            
            with torch.no_grad():
                pred = self.inception(batch)
                pred = F.softmax(pred, dim=1)
                predictions.append(pred)
        
        return torch.cat(predictions, dim=0)
    
    def compute(self) -> Tuple[float, float]:
        """Calcule l'Inception Score (moyenne et écart-type)."""
        if not self.predictions:
            logger.warning("Pas de prédictions pour calculer IS")
            return 0.0, 0.0
        
        # Concaténer toutes les prédictions
        all_predictions = torch.cat(self.predictions, dim=0).numpy()
        
        # Diviser en splits
        split_size = all_predictions.shape[0] // self.splits
        scores = []
        
        for i in range(self.splits):
            start_idx = i * split_size
            end_idx = (i + 1) * split_size if i < self.splits - 1 else all_predictions.shape[0]
            
            split_predictions = all_predictions[start_idx:end_idx]
            
            # Calculer p(y)
            py = np.mean(split_predictions, axis=0)
            
            # Calculer KL divergence
            kl_div = split_predictions * (np.log(split_predictions + 1e-16) - np.log(py + 1e-16))
            kl_div = np.mean(np.sum(kl_div, axis=1))
            
            scores.append(np.exp(kl_div))
        
        return float(np.mean(scores)), float(np.std(scores))


class LPIPSDistance(GANMetric):
    """Learned Perceptual Image Patch Similarity (LPIPS)."""
    
    def __init__(self, device: str = 'cuda', net: str = 'alex'):
        super().__init__(device)
        
        if not LPIPS_AVAILABLE:
            raise ImportError("lpips requis pour LPIPSDistance")
        
        self.lpips_model = lpips.LPIPS(net=net).to(device)
        self.distances = []
    
    def reset(self):
        """Remet à zéro les distances."""
        self.distances = []
    
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour avec de nouvelles images."""
        # Assurer que les images sont dans [-1, 1]
        if real_images.max() > 1:
            real_images = real_images * 2 - 1
        if fake_images.max() > 1:
            fake_images = fake_images * 2 - 1
        
        # Calculer LPIPS par paires
        min_size = min(real_images.size(0), fake_images.size(0))
        
        with torch.no_grad():
            for i in range(min_size):
                real_img = real_images[i:i+1].to(self.device)
                fake_img = fake_images[i:i+1].to(self.device)
                
                distance = self.lpips_model(real_img, fake_img)
                self.distances.append(distance.item())
    
    def compute(self) -> float:
        """Calcule la distance LPIPS moyenne."""
        if not self.distances:
            return 0.0
        
        return float(np.mean(self.distances))


class StructuralSimilarity(GANMetric):
    """Structural Similarity Index (SSIM)."""
    
    def __init__(self, device: str = 'cuda', window_size: int = 11, sigma: float = 1.5):
        super().__init__(device)
        
        self.window_size = window_size
        self.sigma = sigma
        self.ssim_values = []
        
        # Créer la fenêtre gaussienne
        self.window = self._create_window(window_size, sigma).to(device)
    
    def _create_window(self, window_size: int, sigma: float) -> torch.Tensor:
        """Crée une fenêtre gaussienne pour SSIM."""
        coords = torch.arange(window_size, dtype=torch.float32)
        coords -= window_size // 2
        
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        
        window = g.outer(g).unsqueeze(0).unsqueeze(0)
        return window
    
    def reset(self):
        """Remet à zéro les valeurs SSIM."""
        self.ssim_values = []
    
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour avec de nouvelles images."""
        # Convertir en grayscale si nécessaire
        if real_images.size(1) == 3:
            real_gray = 0.299 * real_images[:, 0] + 0.587 * real_images[:, 1] + 0.114 * real_images[:, 2]
            real_gray = real_gray.unsqueeze(1)
        else:
            real_gray = real_images
        
        if fake_images.size(1) == 3:
            fake_gray = 0.299 * fake_images[:, 0] + 0.587 * fake_images[:, 1] + 0.114 * fake_images[:, 2]
            fake_gray = fake_gray.unsqueeze(1)
        else:
            fake_gray = fake_images
        
        # Calculer SSIM par paires
        min_size = min(real_gray.size(0), fake_gray.size(0))
        
        for i in range(min_size):
            real_img = real_gray[i:i+1].to(self.device)
            fake_img = fake_gray[i:i+1].to(self.device)
            
            ssim = self._calculate_ssim(real_img, fake_img)
            self.ssim_values.append(ssim)
    
    def _calculate_ssim(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """Calcule SSIM entre deux images."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # Moyennes
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Variances et covariance
        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=self.window_size//2) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=self.window_size//2) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=self.window_size//2) - mu1_mu2
        
        # SSIM
        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        
        ssim_map = numerator / denominator
        return float(ssim_map.mean())
    
    def compute(self) -> float:
        """Calcule la SSIM moyenne."""
        if not self.ssim_values:
            return 0.0
        
        return float(np.mean(self.ssim_values))


class DiversityScore(GANMetric):
    """Score de diversité basé sur la distance moyenne entre images générées."""
    
    def __init__(self, device: str = 'cuda', metric: str = 'l2'):
        super().__init__(device)
        
        self.metric = metric
        self.generated_images = []
    
    def reset(self):
        """Remet à zéro les images générées."""
        self.generated_images = []
    
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor):
        """Met à jour avec de nouvelles images (utilise seulement les fake)."""
        self.generated_images.append(fake_images.cpu())
    
    def compute(self) -> float:
        """Calcule le score de diversité."""
        if not self.generated_images:
            return 0.0
        
        # Concaténer toutes les images
        all_images = torch.cat(self.generated_images, dim=0)
        
        # Aplatir les images
        flattened = all_images.view(all_images.size(0), -1)
        
        # Calculer les distances par paires
        distances = []
        n_images = flattened.size(0)
        
        for i in range(n_images):
            for j in range(i + 1, n_images):
                if self.metric == 'l2':
                    dist = torch.norm(flattened[i] - flattened[j], p=2)
                elif self.metric == 'l1':
                    dist = torch.norm(flattened[i] - flattened[j], p=1)
                elif self.metric == 'cosine':
                    dist = 1 - F.cosine_similarity(flattened[i:i+1], flattened[j:j+1])
                else:
                    raise ValueError(f"Métrique non supportée: {self.metric}")
                
                distances.append(dist.item())
        
        return float(np.mean(distances)) if distances else 0.0


class GANMetricsEvaluator:
    """Évaluateur combiné pour plusieurs métriques GAN."""
    
    def __init__(self, device: str = 'cuda', metrics: Optional[List[str]] = None):
        self.device = device
        
        if metrics is None:
            metrics = ['fid', 'is', 'diversity']
        
        self.metrics = {}
        
        for metric_name in metrics:
            if metric_name == 'fid':
                self.metrics['fid'] = FIDScore(device)
            elif metric_name == 'is':
                self.metrics['is'] = InceptionScore(device)
            elif metric_name == 'lpips' and LPIPS_AVAILABLE:
                self.metrics['lpips'] = LPIPSDistance(device)
            elif metric_name == 'ssim':
                self.metrics['ssim'] = StructuralSimilarity(device)
            elif metric_name == 'diversity':
                self.metrics['diversity'] = DiversityScore(device)
            else:
                logger.warning(f"Métrique non reconnue ou non disponible: {metric_name}")
    
    def evaluate(self, real_images: torch.Tensor, fake_images: torch.Tensor) -> dict:
        """Évalue toutes les métriques."""
        results = {}
        
        for name, metric in self.metrics.items():
            try:
                if name == 'is':
                    mean_score, std_score = metric(real_images, fake_images)
                    results[f'{name}_mean'] = mean_score
                    results[f'{name}_std'] = std_score
                else:
                    score = metric(real_images, fake_images)
                    results[name] = score
                
                logger.info(f"{name.upper()}: {results.get(name, results.get(f'{name}_mean', 'N/A'))}")
                
            except Exception as e:
                logger.error(f"Erreur lors du calcul de {name}: {e}")
                results[name] = float('nan')
        
        return results
    
    def reset_all(self):
        """Remet à zéro toutes les métriques."""
        for metric in self.metrics.values():
            metric.reset()


if __name__ == "__main__":
    # Test des métriques
    logger.info("Test des métriques GAN")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Créer des images de test
    batch_size = 8
    channels = 3
    height, width = 64, 64
    
    real_images = torch.randn(batch_size, channels, height, width)
    fake_images = torch.randn(batch_size, channels, height, width)
    
    # Test de l'évaluateur
    evaluator = GANMetricsEvaluator(device=device)
    results = evaluator.evaluate(real_images, fake_images)
    
    logger.info(f"Résultats des métriques: {results}")
    logger.info("Tests des métriques terminés")