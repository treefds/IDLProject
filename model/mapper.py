from typing import Tuple

import torch
from torch import nn

# TODO: Work In Progress (untested)

class TransformerMapper(nn.Module):
    def __init__(
            self, 
            audio_dim : int, 
            llm_dim : int, 
            prefix_length : int = 40, 
            num_layers : int = 8, 
            num_heads : int = 8, 
            dropout : float = 0.1
    ):
        """
        AudioMapper class.
        Converts pre-trained audio feature embeddings into a sequence of LLM context embeddings.
        
        Params:
        - audio_dim (int): Dimension of pretrained audio embedding.
        - llm_dim (int): Dimension of LM embedding.
        - prefix_length (int): Length of prefix that the audio embedding will be converted to. Default to 40.
        - num_layers (int): Number of transformer layers to be used.
        - num_heads (int): Number of attention heads to be used in transformers.
        - dropout (float): dropout rate.
        """
        super().__init__()
        
        # store parameters
        self.prefix_length = prefix_length
        self.llm_dim = llm_dim

        # define models
        self.project_layer = nn.Linear(audio_dim, prefix_length * llm_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=llm_dim,
            nhead=num_heads,
            dim_feedforward=4 * llm_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # (batch, seq, dim)
            norm_first=True,    # ...
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layernorm = nn.LayerNorm(llm_dim)

    def forward(self, input_emb: torch.Tensor) -> torch.Tensor:
        """
        clip_emb: (batch, clip_dim)
        Returns: (batch, prefix_length, gpt2_dim)
        """

        bsz = input_emb.size(0)

        projected_emb = self.project_layer(input_emb).unsqueeze(1)  # (B, prefix_len * D)
        tokens = torch.reshape(projected_emb, [bsz, self.prefix_length, self.llm_dim])  # (B, prefix_len, D)
        transformed = self.transformer(tokens)  # (B, prefix_len, D)
        prefix_embeddings = self.layernorm(transformed)  # (B, prefix_len, D)

        return prefix_embeddings


if __name__ == "__main__":
    audio_dim = 1024
    llm_dim = 768
    prefix_len = 10

    mapper = TransformerMapper(
        audio_dim=audio_dim,
        llm_dim=llm_dim,
        prefix_length=prefix_len,
        num_layers=4,
        num_heads=8
    )

    clip_features = torch.randn(4, audio_dim)  # 4 images
    prefix_embeds = mapper(clip_features)

    print(prefix_embeds.shape)
    # torch.Size([4, 10, 768])