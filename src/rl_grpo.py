import torch
import torch.nn as nn
import torch.optim as optim

class ToyGRPOTrainer:
    """
    Toy implementation of Group Relative Policy Optimization (GRPO).
    Designed to show the mathematical calculations of group advantages,
    KL divergence estimation, and clipped surrogate loss.
    """
    def __init__(
        self, 
        policy_model: nn.Module, 
        ref_model: nn.Module, 
        beta: float = 0.01, 
        eps: float = 0.2, 
        lr: float = 1e-5
    ):
        self.policy = policy_model
        self.reference = ref_model
        self.beta = beta
        self.eps = eps
        self.optimizer = optim.AdamW(self.policy.parameters(), lr=lr)

    def compute_schulman_kl(self, log_probs_policy: torch.Tensor, log_probs_ref: torch.Tensor) -> torch.Tensor:
        """
        Unbiased Schulman KL divergence estimator (k3 estimator).
        KL = exp(log_ref - log_policy) - (log_ref - log_policy) - 1
        """
        ratio = log_probs_ref - log_probs_policy
        kl = torch.exp(ratio) - ratio - 1
        return kl

    def train_step(self, prompts: torch.Tensor, group_outputs: torch.Tensor, rewards: torch.Tensor):
        """
        Performs a single GRPO training step.
        Args:
            prompts: [B, PromptLen]
            group_outputs: [B, G, SeqLen] (G completions per prompt)
            rewards: [B, G] (scores for each completion)
        """
        B, G, S = group_outputs.shape
        self.optimizer.zero_grad()

        # 1. Flatten inputs for batch processing
        flat_outputs = group_outputs.view(B * G, S)
        flat_prompts = prompts.repeat_interleave(G, dim=0) # [B * G, PromptLen]

        # 2. Compute group relative advantages
        mean_r = rewards.mean(dim=1, keepdim=True) # [B, 1]
        std_r = rewards.std(dim=1, keepdim=True) + 1e-8 # [B, 1]
        advantages = (rewards - mean_r) / std_r # [B, G]
        flat_advantages = advantages.view(-1, 1) # [B * G, 1]

        # 3. Calculate token-level log probabilities
        log_probs_curr, target_masks = self.get_log_probs(self.policy, flat_prompts, flat_outputs)
        with torch.no_grad():
            log_probs_ref, _ = self.get_log_probs(self.reference, flat_prompts, flat_outputs)
            log_probs_old = log_probs_curr.detach()

        # 4. Calculate GRPO Loss per active token
        ratios = torch.exp(log_probs_curr - log_probs_old)
        
        surr1 = ratios * flat_advantages
        surr2 = torch.clamp(ratios, 1.0 - self.eps, 1.0 + self.eps) * flat_advantages
        policy_loss = -torch.min(surr1, surr2)

        kl_div = self.compute_schulman_kl(log_probs_curr, log_probs_ref)
        
        total_loss = (policy_loss + self.beta * kl_div) * target_masks
        loss = total_loss.sum() / target_masks.sum()

        loss.backward()
        self.optimizer.step()
        
        return loss.item(), kl_div.mean().item()

    def get_log_probs(self, model: nn.Module, prompts: torch.Tensor, outputs: torch.Tensor):
        combined = torch.cat([prompts, outputs], dim=-1)
        logits = model(combined) # [Batch, TotalLen, Vocab]
        
        shift_logits = logits[..., prompts.shape[-1] - 1 : -1, :].contiguous()
        shift_labels = outputs.contiguous()
        
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        token_log_probs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        
        mask = (shift_labels != 0).float()
        return token_log_probs, mask
