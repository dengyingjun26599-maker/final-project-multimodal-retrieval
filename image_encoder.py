"""NumPy forward pass for the OpenCLIP ViT-B/32 image encoder.

The model uses the fixed weights and numerical helpers supplied by the course.
"""
from collections.abc import Mapping

import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


class MultiHeadAttention:
    def __init__(self, weights: Mapping[str, np.ndarray], prefix: str, heads: int) -> None:
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x: np.ndarray) -> np.ndarray:
        """TODO-02. Move heads ahead of tokens: [B,N,D] -> [B,H,N,D/H]."""
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.heads, self.head_dim).transpose(0, 2, 1, 3)

    def __call__(self, x: np.ndarray, causal: bool = False) -> np.ndarray:
        # Given: stored linear weights use [out,in]. Parameters stay fixed.
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])

        # TODO-03a: query/key comparisons, scaled by sqrt(head_dim).
        # Swap only K's token and feature axes, keeping the batch and head axes in place.
        scores = (q @ k.swapaxes(-1, -2)) / np.float32(np.sqrt(self.head_dim))

        # Given for later text-encoder compatibility. Images use causal=False.
        if causal:
            scores = causal_mask(scores)
        coefficients = attention_weights(scores)  # supplied numerical helper

        # TODO-03b: mix value rows and move tokens before heads to merge heads.
        # context: [B,H,N,64], merged: [B,N,D].
        context = coefficients @ v
        merged = context.transpose(0, 2, 1, 3).reshape(x.shape)

        # TODO-03c: output projection, using out_weight and out_bias.
        # Transpose the stored [out,in] matrix to get output shape [B,N,D].
        return merged @ self.out_weight.T + self.out_bias


class TransformerBlock:
    def __init__(self, weights: Mapping[str, np.ndarray], prefix: str, heads: int) -> None:
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x: np.ndarray, causal: bool = False) -> np.ndarray:
        # Given: normalize each token and calculate its attention update.
        update = self.attention(self.norm1(x), causal=causal)

        # TODO-04a: add the attention result to the original input.
        residual = x + update

        # Given: the second Norm and the exact checkpoint activation helper.
        u = self.norm2(residual)

        # TODO-04b: MLP = GELU(u @ W1.T + b1) @ W2.T + b2.
        # hidden: [B,N,3072], mlp_update: [B,N,768] for the image tower.
        # The second residual also keeps shape [B,N,D].
        hidden = self.gelu(u @ self.fc1_weight.T + self.fc1_bias)
        mlp_update = hidden @ self.fc2_weight.T + self.fc2_bias
        return residual + mlp_update


class ImageEncoder:
    def __init__(self, weights: Mapping[str, np.ndarray]) -> None:
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']  # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']  # [768,512], already [in,out]

    def patchify(self, images: np.ndarray) -> np.ndarray:
        """TODO-01. Make 49 row-major patches, each flattened in C,H,W order."""
        batch, channels, height, width = images.shape
        patch = 32
        grid_rows, grid_cols = height // patch, width // patch
        # Keep the patch row/column axes separate from the pixel axes.
        grid = images.reshape(batch, channels, grid_rows, patch, grid_cols, patch)
        # Group the pixels of each patch before flattening them into one row.
        return grid.transpose(0, 2, 4, 1, 3, 5).reshape(
            batch, grid_rows * grid_cols, channels * patch * patch
        )

    def embed(self, images: np.ndarray) -> np.ndarray:
        patches = self.patchify(images)  # [B,49,3072]

        # TODO-05a: project patches to [B,49,768]. There is no patch bias.
        embedded_patches = patches @ self.patch_weight.T

        # Given: one supplied CLS row per image.
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # TODO-05b: prepend CLS on the token axis, then add learned positions.
        # Return [B,50,768]. self.position broadcasts over B.
        return np.concatenate((cls, embedded_patches), axis=1) + self.position

    def encode_tokens(self, images: np.ndarray) -> np.ndarray:
        """Provided assembly of token input and the 12 blocks; [B,50,768]."""
        x = self.pre_norm(self.embed(images))
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images: np.ndarray) -> np.ndarray:
        """TODO-06. Return one normalized output token [B,512] per image."""
        tokens = self.encode_tokens(images)

        # Select CLS, apply post_norm, and project with self.projection.
        # [B,50,768] -> [B,768] -> [B,512]. visual.proj is already [in,out].
        # Normalize each image feature independently along the last axis.
        output = self.post_norm(tokens[:, 0, :]) @ self.projection

        return unit_vector(output)
