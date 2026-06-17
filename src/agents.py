"""
Visual Grounding Agents
========================
Speaker and Listener policies for visual referential communication.

Unlike the discrete token-based agents in the text-only version,
these agents operate in the continuous CLIP embedding space:

- Speaker: maps target embedding -> continuous message vector
- Listener: maps (message, candidates) -> selection probability

Both are trained with REINFORCE (policy gradient), with the
Speaker using a continuous reparameterization and the Listener
using a softmax over candidate similarity scores.

This architecture mirrors how humans communicate about visual
objects: the Speaker encodes a visual concept into language,
and the Listener interprets that language to identify the referent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


class SpeakerNetwork(nn.Module):
    """
    Speaker policy: visual embedding -> message embedding.

    The Speaker sees the target image (as CLIP embedding) and
    produces a continuous message vector in the same embedding space.
    This simulates generating a description of the visual concept.

    Architecture: MLP with residual connection
    Input:  target CLIP embedding [embed_dim]
    Output: message embedding [embed_dim] (normalized)
    """

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim

        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.projector = nn.Linear(hidden_dim, embed_dim)

        # Noise scale for exploration (annealed during training)
        self.noise_scale = 0.1

    def forward(self, target_embedding: torch.Tensor) -> torch.Tensor:
        """
        Generate message from target embedding.

        Args:
            target_embedding: CLIP image embedding [batch, embed_dim]

        Returns:
            Normalized message embedding [batch, embed_dim]
        """
        h = self.encoder(target_embedding)
        message = self.projector(h)

        # Add exploration noise during training
        if self.training:
            noise = torch.randn_like(message) * self.noise_scale
            message = message + noise

        return F.normalize(message, dim=-1)


class ListenerNetwork(nn.Module):
    """
    Listener policy: (message, candidates) -> selection.

    The Listener sees the Speaker's message and N candidate image
    embeddings, and selects the most likely referent by computing
    dot-product similarity between message and each candidate.

    This implements a differentiable attention mechanism over
    the candidate set — a form of cross-modal retrieval.

    Architecture: similarity-based selection with learned temperature
    Input:  message [embed_dim] + candidates [n_candidates x embed_dim]
    Output: probability distribution over candidates [n_candidates]
    """

    def __init__(self, embed_dim: int = 512, n_candidates: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_candidates = n_candidates

        # Message refinement network
        self.message_refiner = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        # Learnable temperature for softmax sharpness
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Compute selection probabilities over candidates.

        Args:
            obs: Concatenated [message, candidate_1, ..., candidate_n]
                 [batch, embed_dim * (1 + n_candidates)]

        Returns:
            Selection probabilities [batch, n_candidates]
        """
        # Split observation into message and candidates
        message = obs[:, :self.embed_dim]
        candidates = obs[:, self.embed_dim:].view(-1, self.n_candidates, self.embed_dim)

        # Refine message
        refined_msg = F.normalize(self.message_refiner(message), dim=-1)

        # Compute similarity scores: [batch, n_candidates]
        scores = torch.bmm(
            candidates,
            refined_msg.unsqueeze(-1)
        ).squeeze(-1)

        # Temperature-scaled softmax
        temperature = torch.exp(self.log_temperature).clamp(0.1, 5.0)
        probs = F.softmax(scores / temperature, dim=-1)

        return probs


class VisualGroundingAgents:
    """
    Combined Speaker-Listener system with REINFORCE training.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        n_candidates: int = 4,
        hidden_dim: int = 256,
        lr: float = 1e-3,
    ):
        self.speaker = SpeakerNetwork(embed_dim, hidden_dim)
        self.listener = ListenerNetwork(embed_dim, n_candidates, hidden_dim)

        self.opt_s = torch.optim.Adam(self.speaker.parameters(), lr=lr)
        self.opt_l = torch.optim.Adam(self.listener.parameters(), lr=lr)

        self.embed_dim = embed_dim
        self.n_candidates = n_candidates

    def act(
        self, speaker_obs: torch.Tensor, listener_obs: torch.Tensor
    ):
        """
        Sample actions from both agents.

        Returns:
            message: Speaker's message [embed_dim]
            choice: Listener's selected candidate index
            log_prob_l: Log probability of listener's choice
        """
        # Speaker generates message
        self.speaker.train()
        message = self.speaker(speaker_obs.unsqueeze(0)).squeeze(0)

        # Update listener observation with message
        listener_obs_with_msg = torch.cat([
            message.detach(),
            listener_obs[self.embed_dim:]
        ])

        # Listener selects candidate
        self.listener.train()
        probs = self.listener(listener_obs_with_msg.unsqueeze(0)).squeeze(0)
        dist = Categorical(probs)
        choice = dist.sample()
        log_prob_l = dist.log_prob(choice)

        return message, choice.item(), log_prob_l, message

    def update(
        self,
        speaker_obs_batch: torch.Tensor,
        listener_obs_batch: torch.Tensor,
        messages_batch: torch.Tensor,
        choices_batch: torch.Tensor,
        rewards_batch: torch.Tensor,
    ):
        """
        REINFORCE update for both agents.
        """
        # Normalize rewards
        if rewards_batch.std() > 1e-8:
            rewards_norm = (rewards_batch - rewards_batch.mean()) / (rewards_batch.std() + 1e-8)
        else:
            rewards_norm = rewards_batch - rewards_batch.mean()

        # Speaker forward
        self.speaker.train()
        messages = self.speaker(speaker_obs_batch)

        # Listener forward with Speaker's messages
        listener_obs_with_msg = torch.cat([
            messages,
            listener_obs_batch[:, self.embed_dim:]
        ], dim=1)

        self.listener.train()
        probs = self.listener(listener_obs_with_msg)
        dist = Categorical(probs)
        log_probs_l = dist.log_prob(choices_batch)

        # Speaker loss: maximize cosine similarity between message and target
        speaker_sim_loss = -F.cosine_similarity(messages, speaker_obs_batch).mean()

        # Listener REINFORCE loss
        listener_reinforce_loss = -(log_probs_l * rewards_norm).mean()

        # Combined loss
        loss = speaker_sim_loss + listener_reinforce_loss

        self.opt_s.zero_grad()
        self.opt_l.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.speaker.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(self.listener.parameters(), 1.0)
        self.opt_s.step()
        self.opt_l.step()

        return loss.item()
