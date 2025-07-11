"""Module d'analyse du dataset d'œuvres d'art."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
import cv2
from PIL import Image
from loguru import logger

from ..config import settings, get_artists_csv_path, get_artist_path, get_resized_images_path


class DatasetAnalyzer:
    """Analyseur du dataset d'œuvres d'art."""
    
    def __init__(self):
        self.artists_df = None
        self.image_stats = {}
        self.load_artists_data()
    
    def load_artists_data(self) -> pd.DataFrame:
        """Charge les données des artistes depuis le CSV."""
        try:
            csv_path = get_artists_csv_path()
            self.artists_df = pd.read_csv(csv_path)
            logger.info(f"Données de {len(self.artists_df)} artistes chargées")
            return self.artists_df
        except Exception as e:
            logger.error(f"Erreur lors du chargement des données: {e}")
            return pd.DataFrame()
    
    def analyze_artists_distribution(self) -> Dict:
        """Analyse la distribution des artistes par genre, nationalité, etc."""
        if self.artists_df is None or self.artists_df.empty:
            return {}
        
        analysis = {
            'total_artists': len(self.artists_df),
            'genres': self.artists_df['genre'].value_counts().to_dict(),
            'nationalities': self.artists_df['nationality'].value_counts().to_dict(),
            'paintings_count': self.artists_df['paintings'].describe().to_dict(),
            'years_range': {
                'earliest': self.artists_df['years'].min(),
                'latest': self.artists_df['years'].max()
            }
        }
        
        logger.info(f"Analyse terminée: {analysis['total_artists']} artistes")
        return analysis
    
    def count_images_per_artist(self) -> Dict[str, int]:
        """Compte le nombre d'images disponibles par artiste."""
        image_counts = {}
        
        # Vérifier les images dans le dossier resized
        resized_path = get_resized_images_path()
        if resized_path.exists():
            for image_file in resized_path.glob("*.jpg"):
                artist_name = "_".join(image_file.stem.split("_")[:-1])
                image_counts[artist_name] = image_counts.get(artist_name, 0) + 1
        
        # Vérifier les dossiers d'artistes individuels
        images_base_path = settings.dataset_path / "images" / "images"
        if images_base_path.exists():
            for artist_folder in images_base_path.iterdir():
                if artist_folder.is_dir():
                    count = len(list(artist_folder.glob("*.jpg")))
                    if count > 0:
                        image_counts[artist_folder.name] = count
        
        self.image_stats = image_counts
        logger.info(f"Images comptées pour {len(image_counts)} artistes")
        return image_counts
    
    def analyze_image_properties(self, sample_size: int = 100) -> Dict:
        """Analyse les propriétés des images (taille, couleurs, etc.)."""
        properties = {
            'dimensions': [],
            'aspect_ratios': [],
            'color_channels': [],
            'file_sizes': []
        }
        
        resized_path = get_resized_images_path()
        if not resized_path.exists():
            logger.warning("Dossier d'images redimensionnées non trouvé")
            return properties
        
        image_files = list(resized_path.glob("*.jpg"))[:sample_size]
        
        for img_path in image_files:
            try:
                # Analyser avec PIL
                with Image.open(img_path) as img:
                    width, height = img.size
                    properties['dimensions'].append((width, height))
                    properties['aspect_ratios'].append(width / height)
                    properties['color_channels'].append(len(img.getbands()))
                
                # Taille du fichier
                properties['file_sizes'].append(img_path.stat().st_size)
                
            except Exception as e:
                logger.warning(f"Erreur lors de l'analyse de {img_path}: {e}")
        
        # Calculer les statistiques
        if properties['dimensions']:
            dimensions_array = np.array(properties['dimensions'])
            properties['avg_width'] = np.mean(dimensions_array[:, 0])
            properties['avg_height'] = np.mean(dimensions_array[:, 1])
            properties['avg_aspect_ratio'] = np.mean(properties['aspect_ratios'])
            properties['avg_file_size'] = np.mean(properties['file_sizes'])
        
        logger.info(f"Propriétés analysées pour {len(image_files)} images")
        return properties
    
    def plot_artists_distribution(self, save_path: str = None):
        """Crée des graphiques de distribution des artistes."""
        if self.artists_df is None or self.artists_df.empty:
            logger.error("Aucune donnée d'artiste disponible")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Analyse du Dataset d\'Artistes', fontsize=16)
        
        # Distribution par genre
        genre_counts = self.artists_df['genre'].str.split(',').explode().str.strip().value_counts().head(10)
        axes[0, 0].bar(range(len(genre_counts)), genre_counts.values)
        axes[0, 0].set_title('Top 10 Genres Artistiques')
        axes[0, 0].set_xticks(range(len(genre_counts)))
        axes[0, 0].set_xticklabels(genre_counts.index, rotation=45, ha='right')
        
        # Distribution par nationalité
        nationality_counts = self.artists_df['nationality'].value_counts().head(10)
        axes[0, 1].bar(range(len(nationality_counts)), nationality_counts.values)
        axes[0, 1].set_title('Top 10 Nationalités')
        axes[0, 1].set_xticks(range(len(nationality_counts)))
        axes[0, 1].set_xticklabels(nationality_counts.index, rotation=45, ha='right')
        
        # Distribution du nombre de peintures
        axes[1, 0].hist(self.artists_df['paintings'], bins=20, edgecolor='black')
        axes[1, 0].set_title('Distribution du Nombre de Peintures')
        axes[1, 0].set_xlabel('Nombre de peintures')
        axes[1, 0].set_ylabel('Nombre d\'artistes')
        
        # Images disponibles par artiste
        if self.image_stats:
            artists = list(self.image_stats.keys())[:15]
            counts = [self.image_stats[artist] for artist in artists]
            axes[1, 1].bar(range(len(artists)), counts)
            axes[1, 1].set_title('Images Disponibles (Top 15 Artistes)')
            axes[1, 1].set_xticks(range(len(artists)))
            axes[1, 1].set_xticklabels([a.replace('_', ' ') for a in artists], rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Graphique sauvegardé: {save_path}")
        
        plt.show()
    
    def generate_report(self) -> str:
        """Génère un rapport complet d'analyse du dataset."""
        if self.artists_df is None:
            return "Aucune donnée disponible"
        
        analysis = self.analyze_artists_distribution()
        image_counts = self.count_images_per_artist()
        image_props = self.analyze_image_properties()
        
        report = f"""
# Rapport d'Analyse du Dataset d'Œuvres d'Art

## Statistiques Générales
- **Nombre total d'artistes**: {analysis.get('total_artists', 0)}
- **Images disponibles**: {sum(image_counts.values()) if image_counts else 0}
- **Artistes avec images**: {len(image_counts)}

## Distribution par Genre
"""
        
        if 'genres' in analysis:
            for genre, count in list(analysis['genres'].items())[:5]:
                report += f"- {genre}: {count} artistes\n"
        
        report += "\n## Distribution par Nationalité\n"
        if 'nationalities' in analysis:
            for nationality, count in list(analysis['nationalities'].items())[:5]:
                report += f"- {nationality}: {count} artistes\n"
        
        report += "\n## Top 10 Artistes (par nombre d'images)\n"
        if image_counts:
            sorted_artists = sorted(image_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            for artist, count in sorted_artists:
                report += f"- {artist.replace('_', ' ')}: {count} images\n"
        
        if image_props and 'avg_width' in image_props:
            report += f"""
## Propriétés des Images
- **Dimensions moyennes**: {image_props['avg_width']:.0f} x {image_props['avg_height']:.0f} pixels
- **Ratio d'aspect moyen**: {image_props['avg_aspect_ratio']:.2f}
- **Taille moyenne**: {image_props['avg_file_size']/1024:.1f} KB
"""
        
        logger.info("Rapport d'analyse généré")
        return report
    
    def get_artist_info(self, artist_name: str) -> Dict:
        """Retourne les informations détaillées d'un artiste."""
        if self.artists_df is None:
            return {}
        
        # Rechercher l'artiste (gestion des variations de noms)
        artist_row = None
        for _, row in self.artists_df.iterrows():
            if artist_name.lower() in row['name'].lower() or row['name'].lower() in artist_name.lower():
                artist_row = row
                break
        
        if artist_row is None:
            return {'error': f'Artiste {artist_name} non trouvé'}
        
        info = {
            'name': artist_row['name'],
            'years': artist_row['years'],
            'genre': artist_row['genre'],
            'nationality': artist_row['nationality'],
            'bio': artist_row['bio'][:200] + '...' if len(artist_row['bio']) > 200 else artist_row['bio'],
            'wikipedia': artist_row['wikipedia'],
            'paintings_count': artist_row['paintings'],
            'available_images': self.image_stats.get(artist_name, 0)
        }
        
        return info


if __name__ == "__main__":
    # Test de l'analyseur
    analyzer = DatasetAnalyzer()
    
    # Générer le rapport
    report = analyzer.generate_report()
    print(report)
    
    # Créer les graphiques
    analyzer.plot_artists_distribution("dataset_analysis.png")