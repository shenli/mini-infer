import torch
import torch.nn as nn
import logging
from mini_infer.attention.context import PagedDecodeContext
from mini_infer.models.layers import RotaryEmbedding, RMSNorm, SwiGLU, apply_rope
from mini_infer.config import ModelConfig
from mini_infer.attention.naive_backend import scaled_dot_product_attention
from mini_infer.attention.base import AttentionContext
from mini_infer.kv_cache import KVCache

logger = logging.getLogger(__name__)

class Qwen3Attention(nn.Module):
    """
    A Qwen3 attention layer. 
    Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modular_qwen3.py for more details.

    Args:
        config: ModelConfig
            The configuration for the model.

    Returns:
        A Qwen3Attention object.
    """
    def __init__(self, config: ModelConfig, layer_id: int):
        super().__init__()
        
        self.layer_id = layer_id


        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.num_groups = (
            self.num_q_heads // self.num_kv_heads
        )

        q_size = self.num_q_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(
            config.hidden_size, q_size, bias=False
        )

        self.k_proj = nn.Linear(
            config.hidden_size, kv_size, bias=False
        )

        self.v_proj = nn.Linear(
            config.hidden_size, kv_size, bias=False
        )

        self.o_proj = nn.Linear(
            q_size, config.hidden_size, bias=False
        )

        self.q_norm = RMSNorm(
            self.head_dim, config.rms_norm_eps
        )

        self.k_norm = RMSNorm(
            self.head_dim, config.rms_norm_eps
        )

    def forward(
        self,
        x,
        cos,
        sin,
        mask,
        kv_cache: KVCache | None = None,
        paged_context: PagedDecodeContext | None = None,
    ):
        b, t, _ = x.shape

        def split_heads(tensor, num_heads):
            return tensor.reshape(
                b, t, num_heads, self.head_dim
            ).transpose(1, 2)

        q = split_heads(
            self.q_proj(x), self.num_q_heads
        )

        k = split_heads(
            self.k_proj(x), self.num_kv_heads
        )

        v = split_heads(
            self.v_proj(x), self.num_kv_heads
        )

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if paged_context is not None:
            # use paged attetion kernel, FlashInfer
            paged_context.write(
                self.layer_id,
                k,
                v,
            )

            out = paged_context.attend(
                self.layer_id,
                q,
            )
        else:
            # Use native attention kernel
            # Write new KV and read all historical KV.
            if kv_cache is not None:
                k, v = kv_cache.update(
                    self.layer_id,
                    k,
                    v,
                )

            k = k.repeat_interleave(
                self.num_groups, dim=1
            )

            v = v.repeat_interleave(
                self.num_groups, dim=1
            )

            out = scaled_dot_product_attention(
                q, k, v, mask=mask
            )

        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out)

class Qwen3DecoderLayer(nn.Module):
    """
    A Qwen3 decoder layer. Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py

    Args:
        config: ModelConfig
            The configuration for the model.

    Returns:
        A Qwen3DecoderLayer object.
    """
    def __init__(self, config: ModelConfig, layer_id: int):
        super().__init__()

        self.self_attn = Qwen3Attention(config, layer_id=layer_id)

        self.mlp = SwiGLU(
            config.hidden_size,
            config.intermediate_size,
        )

        self.input_layernorm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

    def forward(
        self, 
        x, 
        cos, 
        sin, 
        mask, 
        kv_cache: KVCache | None = None,
        paged_context: PagedDecodeContext | None = None,
    ):
        x = x + self.self_attn(
            self.input_layernorm(x),
            cos,
            sin,
            mask,
            kv_cache=kv_cache,
            paged_context=paged_context,
        )

        return x + self.mlp(
            self.post_attention_layernorm(x)
        )

class Qwen3Model(nn.Module):
    """
    A Qwen3 language model, decoder only.
    Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py

    Args:
        config: ModelConfig
            The configuration for the model.

    Returns:
        A Qwen3Model object.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config
        """
        The embedding layer.
        """
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        """
        The decoder layers, #N_layers transformer blocks
        """
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config, layer_id=i)
            for i in range(config.num_hidden_layers)
        )

        """
        The post-attention layernorm.
        """
        self.norm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

        """
        The rotary embedding
        """
        self.rotary_emb = RotaryEmbedding(
            config.head_dim,
            config.rope_theta,
        )

    def forward(
        self, 
        input_ids, 
        positions=None, 
        kv_cache: KVCache | None = None,
        paged_context: AttentionContext | None = None,
        mask: torch.Tensor | None = None,
    ):
        b, t = input_ids.shape

        if positions is None:
            past_len = (
                kv_cache.get_seq_length()
                if kv_cache is not None
                else 0
            )
            positions = torch.arange(
                past_len,
                past_len + t,
                device=input_ids.device,
            ).unsqueeze(0).expand(b, -1)

        """
        TokenIDs to embeddings.
        [batch_size, sequence_length] -> [batch_size, sequence_length, hidden_size]
        """
        x = self.embed_tokens(input_ids)

        """
        RoPE: Rotary Position Embedding
        Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modular_qwen3.py for more details.
        [batch_size, sequence_length, hidden_size] -> [batch_size, sequence_length, hidden_size]
        """
        cos, sin = self.rotary_emb(
            positions, x.dtype
        )

        """
        Transformer blocks.
        [batch_size, sequence_length, hidden_size] -> [batch_size, sequence_length, hidden_size]
        """
        for layer in self.layers:
            x = layer(x, cos, sin, mask, kv_cache=kv_cache, paged_context=paged_context)

        """
        Post-attention layernorm.
        [batch_size, sequence_length, hidden_size] -> [batch_size, sequence_length, hidden_size]
        """
        return self.norm(x)

class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config
        self.model = Qwen3Model(config)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = (
                self.model.embed_tokens.weight
            )

    def forward(
        self, 
        input_ids, 
        positions=None,
        *,
        last_token_only: bool = False,
        kv_cache: KVCache | None = None,
        paged_context: AttentionContext | None = None,
        mask: torch.Tensor | None = None,
        last_token_indices: torch.Tensor | None = None,
    ):
        hidden_states = self.model(
            input_ids, positions, kv_cache=kv_cache, paged_context = paged_context, mask=mask
        )

        if last_token_indices is not None:

            if hidden_states.size(0) != 1:
                raise ValueError(
                    "Expected packed hidden states"
                )

            hidden_states = (
                hidden_states[0]
                .index_select(0, last_token_indices)
                .unsqueeze(1)
            )

        elif last_token_only:
            hidden_states = hidden_states[:, -1:, :]

        return self.lm_head(hidden_states)