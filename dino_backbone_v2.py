import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
import math

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # x: [Batch, Tokens, Dim]
        return F.avg_pool1d(x.clamp(min=self.eps).pow(self.p).transpose(1, 2), 
                            kernel_size=x.size(1)).transpose(1, 2).pow(1./self.p)

class AttentionPooling(nn.Module):
    def __init__(self, input_dim, num_heads=8, dropout=0.1):
        super().__init__()
        # 1. The "Query" is a learnable parameter. 
        # Think of it as a "Magnet" that attracts relevant information from the patches.
        self.query = nn.Parameter(torch.randn(1, 1, input_dim))
        
        # 2. Multi-Head Attention
        self.attn = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, batch_first=True)
        
        # 3. Normalization & Dropout for stability
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialization
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, x, return_attention=False):
        """
        x: [Batch, Num_Patches, Dim] (The output from DINO backbone)
        """
        batch_size = x.size(0)
        
        # Expand the learnable query to match the batch size
        # Shape: [Batch, 1, Dim]
        query_token = self.query.repeat(batch_size, 1, 1)
        
        # Apply Attention
        # query=The Magnet, key=The Patches, value=The Patches
        # attn_output shape: [Batch, 1, Dim]
        # attn_weights shape: [Batch, Num_Heads, 1, Num_Patches]
        attn_output, attn_weights = self.attn(query=query_token, key=x, value=x)
        
        # Squeeze to remove the sequence dimension -> [Batch, Dim]
        out = attn_output.squeeze(1)
        
        norm_out = self.norm(self.dropout(out))
        
        if return_attention:
            return norm_out, attn_weights
            
        return norm_out


class DINOv3FineGrained(nn.Module):
    def __init__(self, model_name, num_classes, num_registers=4):
        """
        num_classes: Number of target classes
        num_registers: DINOv3 usually has 4. Check your specific config 
                       (often found in config.num_register_tokens).
                       If the user sees 3 extra, set this to 3.
        """
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.num_registers = num_registers
        
        # Determine Backbone Output Dimension
        backbone_dim = self.backbone.config.hidden_size
        
        self.pooling = AttentionPooling(input_dim=backbone_dim, num_heads=8)
        
        self.head = nn.Linear(backbone_dim, num_classes)

    def forward(self, pixel_values, return_attention=False):
        outputs = self.backbone(pixel_values=pixel_values)
        
        # Full sequence: [Batch, 1 (CLS) + N (Regs) + M (Patches), Dim]
        last_hidden_state = outputs.last_hidden_state
        
        # 1. Identify spatial patches (Skip CLS and Registers)
        patch_start_index = 1 + self.num_registers
        patch_tokens = last_hidden_state[:, patch_start_index:, :]
        
        # 2. Apply Attention Pooling
        # The pooling mechanism now intelligently aggregates the patches
        vector, attn_weights = self.pooling(patch_tokens, return_attention=True)
        
        # 3. Projection
        logits = self.head(vector)
        
        if return_attention:
            return logits, attn_weights
            
        return logits

class CurricularFace(nn.Module):
    def __init__(self, in_features, out_features, m=0.5, s=64):
        """
        in_features: Embedding size (e.g., 512)
        out_features: Number of classes
        m: Margin (0.5 is standard)
        s: Scale (64 is standard)
        """
        super(CurricularFace, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.m = m
        self.s = s
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.threshold = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
        
        # The weight matrix (Prototype vectors)
        self.kernel = nn.Parameter(torch.Tensor(in_features, out_features))
        self.register_buffer('t', torch.zeros(1)) # Curriculum parameter
        nn.init.normal_(self.kernel, std=0.01)

    def forward(self, embeddings, label):
        # Force FP32 for loss calculation to ensure stability and avoid scatter dtype mismatch
        with torch.amp.autocast('cuda', enabled=False):
            # 1. Normalize Embeddings and Weights
            embeddings = embeddings.float()
            embeddings = F.normalize(embeddings, p=2, dim=1)
            kernel_norm = F.normalize(self.kernel, p=2, dim=0).float()
            
            # 2. Calculate Cosine Similarity
            # [Batch, Classes]
            cosine = torch.mm(embeddings, kernel_norm)
            cosine = cosine.clamp(-1, 1)  # numerical stability

            # 3. Get the cosine of the target class
            target_logit = torch.gather(cosine, 1, label.view(-1, 1))

            # 4. Calculate Hard Sample Curriculum
            # This 't' automatically moves during training to focus on harder samples
            if self.training:
                with torch.no_grad():
                    self.t = target_logit.mean() * 0.01 + (1 - 0.01) * self.t

            # 5. Apply Margin to Target
            # cos(theta + m)
            sin_theta = torch.sqrt(1.0 - torch.pow(target_logit, 2))
            cos_theta_m = target_logit * self.cos_m - sin_theta * self.sin_m
            
            # Robustness condition
            final_target_logit = torch.where(
                target_logit > self.threshold,
                cos_theta_m,
                target_logit - self.mm
            )

            # 6. Apply Curricular Masking to Negatives (The "Magic" part)
            # If a negative class is "hard" (score > target_logit + t), we amplify it
            mask = cosine > cos_theta_m
            hard_example = cosine[mask]
            
            # This formula penalizes hard negatives more than standard ArcFace
            with torch.no_grad():
                t_value = self.t.item()
                
            cosine_masked = cosine.clone()
            cosine_masked[mask] = hard_example * (t_value + hard_example)
            
            # 7. Replace the target column with the margin-adjusted logit
            output = cosine_masked.scatter(1, label.view(-1, 1), final_target_logit)
            output = output * self.s
            
            return F.cross_entropy(output, label)


if __name__ == "__main__":
    # How to verify the number of registers automatically:
    model_name = "facebook/dinov3-vit-large-patch14-register" # Example name
    
    # Load config first to check registers
    config = AutoConfig.from_pretrained(model_name)
    
    # Try to find register count in config, default to 4 if not found (standard for DINOv3)
    # Note: The specific config key might be 'num_register_tokens' or similar
    n_regs = getattr(config, "num_register_tokens", 4) 
    print(f"Detected {n_regs} register tokens.")
    
    model = DINOv3FineGrained(model_name, num_registers=n_regs)