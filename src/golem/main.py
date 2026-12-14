from dataclasses import dataclass

#########################
# Config
#########################

@dataclass
class Config:
    vocab_size: int = 32000
    d_model: int = 512        
    n_layers: int = 8
    n_heads: int = 8            
    n_kv_heads: int = 2         
    d_ff: int = 1408           
    max_seq_len: int = 2048
    rope_theta: float = 10000.0  
    norm_eps: float = 1e-6
    qk_norm: bool = True        
    tie_embeddings: bool = True
    dropout: float = 0.0
    n_experts: int = 0
    top_k: int = 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

