"""Routes de l'API pour la génération d'images avec GAN."""

import asyncio
import io
import base64
from typing import List, Optional, Dict, Any
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from PIL import Image
import torch
import numpy as np
from loguru import logger

from .models import (
    GenerationRequest, GenerationResponse, GeneratedImage,
    InterpolationRequest, InterpolationResponse,
    StyleTransferRequest, ModelInfo, ModelsListResponse,
    HealthResponse, ErrorResponse, ModelType
)
from .utils import (
    tensor_to_pil, pil_to_base64, base64_to_pil, pil_to_tensor,
    resize_image, interpolate_latent_vectors,
    validate_latent_vector, get_device_info,
    cleanup_memory, Timer, create_generated_image
)
from src.training.utils import set_random_seed
from src.config import settings

# Créer le routeur
router = APIRouter()

# Instance globale du gestionnaire de modèles
model_manager = None

def get_model_manager():
    """Dépendance pour obtenir le gestionnaire de modèles."""
    global model_manager
    if model_manager is None:
        from .models import ModelManager
        model_manager = ModelManager(models_dir=settings.models_dir)
    return model_manager


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Vérification de l'état de l'API."""
    try:
        device_info = get_device_info()
        return HealthResponse(
            status="healthy",
            message="API is running",
            device=device_info["device"],
            gpu_available=device_info["gpu_available"],
            memory_info=device_info.get("memory_info", {})
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@router.get("/models", response_model=ModelsListResponse)
async def list_models(manager: Any = Depends(get_model_manager)):
    """Liste tous les modèles disponibles."""
    try:
        models = await manager.list_models()
        return ModelsListResponse(models=models)
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_name}", response_model=ModelInfo)
async def get_model_info(model_name: str, manager: Any = Depends(get_model_manager)):
    """Obtient les informations d'un modèle spécifique."""
    try:
        model_info = await manager.get_model_info(model_name)
        if not model_info:
            raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
        return model_info
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get model info for {model_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate", response_model=GenerationResponse)
async def generate_images(
    request: GenerationRequest,
    background_tasks: BackgroundTasks,
    manager: Any = Depends(get_model_manager)
):
    """Génère des images avec un modèle GAN."""
    try:
        # Valider les paramètres
        if request.num_images <= 0 or request.num_images > 16:
            raise HTTPException(status_code=400, detail="num_images must be between 1 and 16")
        
        # Définir la graine aléatoire si fournie
        if request.seed is not None:
            set_random_seed(request.seed)
        
        # Charger le modèle
        model = await manager.load_model(request.model_name)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model {request.model_name} not found")
        
        with Timer() as timer:
            # Générer les images
            if request.latent_vector:
                # Utiliser le vecteur latent fourni
                latent = validate_latent_vector(request.latent_vector, model.latent_dim)
                latent = latent.unsqueeze(0).repeat(request.num_images, 1)
            else:
                # Générer un vecteur latent aléatoire
                latent = model.generate_noise(request.num_images)
            
            # Générer les images
            with torch.no_grad():
                fake_images = model.generator(latent)
            
            # Convertir en images
            generated_images = []
            for i, img_tensor in enumerate(fake_images):
                # Redimensionner si nécessaire
                if request.image_size and request.image_size != img_tensor.shape[-1]:
                    img_tensor = resize_image(img_tensor, request.image_size)
                
                # Convertir en base64
                img_pil = tensor_to_pil(img_tensor)
                img_base64 = pil_to_base64(img_pil, format=request.format)
                
                generated_image = create_generated_image(
                    image=img_pil,
                    format=request.format,
                    seed=request.seed,
                    latent_vector=latent[i].cpu().numpy().tolist() if request.include_latent else None
                )
                generated_images.append(generated_image)
        
        # Nettoyer la mémoire en arrière-plan
        background_tasks.add_task(cleanup_memory)
        
        return GenerationResponse(
            images=generated_images,
            generation_time=timer.elapsed,
            model_used=request.model_name,
            parameters={
                "num_images": request.num_images,
                "seed": request.seed,
                "image_size": request.image_size,
                "format": request.format
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@router.post("/interpolate", response_model=InterpolationResponse)
async def interpolate_latent_space(
    request: InterpolationRequest,
    background_tasks: BackgroundTasks,
    manager: Any = Depends(get_model_manager)
):
    """Interpole entre deux vecteurs latents."""
    try:
        # Valider les paramètres
        if request.steps <= 1 or request.steps > 50:
            raise HTTPException(status_code=400, detail="steps must be between 2 and 50")
        
        # Charger le modèle
        model = await manager.load_model(request.model_name)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model {request.model_name} not found")
        
        with Timer() as timer:
            # Valider les vecteurs latents
            start_latent = validate_latent_vector(request.start_latent, model.latent_dim)
            end_latent = validate_latent_vector(request.end_latent, model.latent_dim)
            
            # Interpoler
            interpolated_latents = interpolate_latent_vectors(
                start_latent, end_latent, request.steps, request.interpolation_method
            )
            
            # Générer les images
            generated_images = []
            with torch.no_grad():
                for i, latent in enumerate(interpolated_latents):
                    fake_image = model.generator(latent.unsqueeze(0))
                    
                    # Redimensionner si nécessaire
                    if request.image_size and request.image_size != fake_image.shape[-1]:
                        fake_image = resize_image(fake_image[0], request.image_size)
                    else:
                        fake_image = fake_image[0]
                    
                    # Convertir en base64
                    img_pil = tensor_to_pil(fake_image)
                    img_base64 = pil_to_base64(img_pil, format=request.format)
                    
                    generated_image = create_generated_image(
                        image=img_pil,
                        format=request.format,
                        latent_vector=latent.cpu().numpy().tolist() if request.include_latent else None,
                        metadata={"interpolation_step": i, "total_steps": request.steps}
                    )
                    generated_images.append(generated_image)
        
        # Nettoyer la mémoire en arrière-plan
        background_tasks.add_task(cleanup_memory)
        
        return InterpolationResponse(
            images=generated_images,
            interpolation_time=timer.elapsed,
            model_used=request.model_name,
            parameters={
                "steps": request.steps,
                "interpolation_method": request.interpolation_method,
                "image_size": request.image_size,
                "format": request.format
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Interpolation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Interpolation failed: {str(e)}")


@router.post("/style-transfer", response_model=GenerationResponse)
async def style_transfer(
    request: StyleTransferRequest,
    background_tasks: BackgroundTasks,
    manager: Any = Depends(get_model_manager)
):
    """Effectue un transfert de style avec CycleGAN."""
    try:
        # Vérifier que le modèle est un CycleGAN
        model_info = await manager.get_model_info(request.model_name)
        if not model_info or model_info.model_type != ModelType.CYCLEGAN:
            raise HTTPException(
                status_code=400, 
                detail=f"Model {request.model_name} is not a CycleGAN model"
            )
        
        # Charger le modèle
        model = await manager.load_model(request.model_name)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model {request.model_name} not found")
        
        with Timer() as timer:
            # Convertir l'image d'entrée
            input_pil = base64_to_pil(request.input_image)
            input_tensor = pil_to_tensor(input_pil)
            
            # Redimensionner si nécessaire
            if request.image_size:
                input_tensor = resize_image(input_tensor, request.image_size)
            
            # Ajouter la dimension batch
            input_tensor = input_tensor.unsqueeze(0)
            
            # Effectuer le transfert de style
            with torch.no_grad():
                if request.direction == "A2B":
                    output_tensor = model.generator_A2B(input_tensor)
                else:
                    output_tensor = model.generator_B2A(input_tensor)
            
            # Convertir en base64
            output_tensor = output_tensor[0]  # Retirer la dimension batch
            img_pil = tensor_to_pil(output_tensor)
            img_base64 = pil_to_base64(img_pil, format=request.format)
            
            generated_image = create_generated_image(
                image=img_pil,
                format=request.format,
                metadata={
                    "style_transfer": True,
                    "direction": request.direction,
                    "style_strength": request.style_strength
                }
            )
        
        # Nettoyer la mémoire en arrière-plan
        background_tasks.add_task(cleanup_memory)
        
        return GenerationResponse(
            images=[generated_image],
            generation_time=timer.elapsed,
            model_used=request.model_name,
            parameters={
                "direction": request.direction,
                "style_strength": request.style_strength,
                "image_size": request.image_size,
                "format": request.format
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Style transfer failed: {e}")
        raise HTTPException(status_code=500, detail=f"Style transfer failed: {str(e)}")


@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload une image et la convertit en base64."""
    try:
        # Vérifier le type de fichier
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Lire l'image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convertir en RGB si nécessaire
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convertir en base64
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return {
            "image_base64": img_base64,
            "size": image.size,
            "format": "JPEG",
            "filename": file.filename
        }
    
    except Exception as e:
        logger.error(f"Image upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Image upload failed: {str(e)}")


@router.delete("/models/{model_name}")
async def unload_model(model_name: str, manager: Any = Depends(get_model_manager)):
    """Décharge un modèle de la mémoire."""
    try:
        success = await manager.unload_model(model_name)
        if success:
            return {"message": f"Model {model_name} unloaded successfully"}
        else:
            raise HTTPException(status_code=404, detail=f"Model {model_name} not found or not loaded")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to unload model {model_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cleanup")
async def cleanup_resources(background_tasks: BackgroundTasks):
    """Nettoie les ressources mémoire."""
    try:
        background_tasks.add_task(cleanup_memory)
        return {"message": "Cleanup initiated"}
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))