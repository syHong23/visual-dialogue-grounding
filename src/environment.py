"""
Visual Dialogue Grounding Environment
=======================================
Extends the text-only referential game to the visual domain using
CLIP embeddings. Speaker and Listener now operate over rich
vision-language representations rather than discrete symbols.

Task:
    - Speaker sees a target image (as CLIP embedding)
    - Speaker produces a continuous message (embedding vector)
    - Listener sees N candidate image embeddings + Speaker's message
    - Listener selects the image that matches the Speaker's description

This directly models the visual grounding problem in HCI:
how do agents (human or AI) establish shared reference to
visual objects through language?

Reference:
    Lazaridou et al. (2017). Multi-Agent Cooperation and the
    Emergence of (Natural) Language. ICLR.
"""

import torch
import numpy as np
from typing import Tuple, Dict


class VisualGroundingEnv:
    """
    Visual referential communication environment.

    Unlike the text-only version, observations are continuous
    CLIP embedding vectors — enabling vision-language grounding.

    Observation spaces:
        Speaker: target embedding [embed_dim]
        Listener: message [embed_dim] + candidate embeddings [n_candidates x embed_dim]

    Action spaces:
        Speaker: continuous message vector [embed_dim] (projected from policy)
        Listener: discrete selection from n_candidates
    """

    def __init__(
        self,
        dataset,
        n_candidates: int = 4,
        embed_dim: int = 512,
    ):
        self.dataset = dataset
        self.n_candidates = n_candidates
        self.embed_dim = embed_dim
        self.n_concepts = dataset.n_concepts

        self.target_idx = None
        self.candidate_indices = None

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a new episode: choose target and distractor candidates.

        Returns:
            speaker_obs: target embedding [embed_dim]
            listener_obs_no_msg: zero message + candidates [embed_dim * (1 + n_candidates)]
        """
        # Sample n_candidates distinct images
        self.candidate_indices = np.random.choice(
            self.n_concepts, size=self.n_candidates, replace=False
        )
        # Target is one of the candidates
        self.target_pos = np.random.randint(self.n_candidates)
        self.target_idx = self.candidate_indices[self.target_pos]

        speaker_obs = self.dataset.get_embedding(self.target_idx)
        listener_obs = self._listener_obs(torch.zeros(self.embed_dim))

        return speaker_obs, listener_obs

    def _listener_obs(self, message: torch.Tensor) -> torch.Tensor:
        """
        Construct listener observation: message + all candidate embeddings.

        Args:
            message: Speaker's message embedding [embed_dim]

        Returns:
            Concatenated observation [(1 + n_candidates) * embed_dim]
        """
        candidate_embeds = torch.stack([
            self.dataset.get_embedding(idx)
            for idx in self.candidate_indices
        ])  # [n_candidates, embed_dim]

        return torch.cat([message, candidate_embeds.flatten()])

    def step(
        self, message: torch.Tensor, listener_choice: int
    ) -> Tuple[torch.Tensor, float, bool, Dict]:
        """
        Execute one dialogue turn.

        Args:
            message: Speaker's continuous message embedding [embed_dim]
            listener_choice: Listener's selected candidate index (0 to n_candidates-1)

        Returns:
            listener_obs: Updated listener observation with message
            reward: +1 if correct, 0 otherwise (shared cooperative reward)
            done: Always True (single-turn episode)
            info: Episode metadata
        """
        listener_obs = self._listener_obs(message)
        reward = 1.0 if listener_choice == self.target_pos else 0.0

        info = {
            "target_idx": self.target_idx,
            "target_pos": self.target_pos,
            "target_label": self.dataset.get_label(self.target_idx),
            "listener_choice": listener_choice,
            "correct": reward == 1.0,
            "candidate_labels": [
                self.dataset.get_label(i) for i in self.candidate_indices
            ],
        }

        return listener_obs, reward, True, info

    def get_obs_sizes(self) -> Tuple[int, int]:
        """
        Returns (speaker_obs_size, listener_obs_size).
        """
        speaker_size = self.embed_dim
        listener_size = self.embed_dim * (1 + self.n_candidates)
        return speaker_size, listener_size
