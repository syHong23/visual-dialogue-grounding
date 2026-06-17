"""
CLIP Encoder Module
====================
Uses OpenAI CLIP to encode both images and text into a shared embedding space.
This is the Vision-Language backbone for the visual dialogue grounding task.

CLIP (Contrastive Language-Image Pre-training) learns to align image and text
representations so that matching image-text pairs have similar embeddings.

Reference:
    Radford et al. (2021). Learning Transferable Visual Models From Natural
    Language Supervision. ICML.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import requests
from io import BytesIO

try:
    from transformers import CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


class CLIPEncoder:
    """
    Wrapper around CLIP for unified image and text encoding.

    Both modalities are projected into the same embedding space,
    enabling cross-modal similarity computation — the foundation
    of visual dialogue grounding.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        if not CLIP_AVAILABLE:
            raise ImportError("transformers not installed. Run: pip install transformers")

        print(f"Loading CLIP model: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        self.embed_dim = self.model.config.projection_dim
        print(f"CLIP loaded. Embedding dim: {self.embed_dim}")

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a PIL image into a normalized CLIP embedding.

        Args:
            image: PIL Image

        Returns:
            Normalized embedding tensor [embed_dim]
        """
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """
        Encode a text string into a normalized CLIP embedding.

        Args:
            text: Input text string

        Returns:
            Normalized embedding tensor [embed_dim]
        """
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1).squeeze(0)

    def encode_images_batch(self, images: list) -> torch.Tensor:
        """Encode a batch of PIL images."""
        inputs = self.processor(images=images, return_tensors="pt")
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1)

    def encode_texts_batch(self, texts: list) -> torch.Tensor:
        """Encode a batch of text strings."""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Cosine similarity between two embeddings."""
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


class SyntheticVisualDataset:
    """
    Synthetic visual grounding dataset using CLIP embeddings.

    Creates diverse visual concepts with associated descriptions,
    simulating a referential communication setting without requiring
    external image downloads.

    Each 'image' is represented by its CLIP text embedding of a
    rich visual description — a valid approximation since CLIP
    aligns image and text in the same embedding space.
    """

    CONCEPTS = [
        # Animals
        ("a red apple on a wooden table", "fruit", 0),
        ("a yellow banana in a fruit bowl", "fruit", 1),
        ("a ripe orange on a white plate", "fruit", 2),
        ("a bunch of green grapes", "fruit", 3),
        # Vehicles
        ("a red sports car on a highway", "vehicle", 4),
        ("a yellow school bus on a street", "vehicle", 5),
        ("a blue bicycle leaning against a wall", "vehicle", 6),
        ("a white airplane in the sky", "vehicle", 7),
        # Nature
        ("a tall green pine tree in a forest", "nature", 8),
        ("a bright yellow sunflower in a garden", "nature", 9),
        ("a red rose with green leaves", "nature", 10),
        ("a white daisy in a meadow", "nature", 11),
        # Animals
        ("a fluffy orange cat sitting on a sofa", "animal", 12),
        ("a golden retriever dog playing fetch", "animal", 13),
        ("a black and white penguin on ice", "animal", 14),
        ("a colorful parrot on a branch", "animal", 15),
    ]

    def __init__(self, encoder: CLIPEncoder):
        self.encoder = encoder
        self.n_concepts = len(self.CONCEPTS)
        print(f"Building visual dataset with {self.n_concepts} concepts...")
        self.embeddings = self._build_embeddings()
        self.labels = [c[0] for c in self.CONCEPTS]
        self.categories = [c[1] for c in self.CONCEPTS]
        print("Dataset ready.")

    def _build_embeddings(self) -> torch.Tensor:
        """Pre-compute CLIP embeddings for all visual concepts."""
        texts = [c[0] for c in self.CONCEPTS]
        return self.encoder.encode_texts_batch(texts)

    def get_embedding(self, idx: int) -> torch.Tensor:
        return self.embeddings[idx]

    def get_label(self, idx: int) -> str:
        return self.labels[idx]

    def get_category(self, idx: int) -> str:
        return self.categories[idx]
