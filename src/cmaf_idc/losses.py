import torch
import torch.nn as nn


class AdaptiveClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_counts, gamma_base=2.0, smoothing=0.02):
        super().__init__()

        counts = torch.tensor(class_counts, dtype=torch.float32)
        priors = counts / counts.sum()
        pi_major = priors.max()

        gamma = gamma_base * torch.pow(pi_major / priors, 0.25)
        alpha = torch.sqrt(pi_major / priors)
        alpha = alpha / alpha.sum() * len(alpha)

        self.register_buffer("gamma", gamma)
        self.register_buffer("alpha", alpha)
        self.smoothing = smoothing

    def forward(self, logits, targets):
        num_classes = logits.size(1)

        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        probs = torch.softmax(logits, dim=1).clamp(1e-7, 1.0 - 1e-7)
        log_probs = torch.log(probs)

        alpha = self.alpha.to(logits.device).view(1, -1)
        gamma = self.gamma.to(logits.device).view(1, -1)

        focal_weight = torch.pow(1.0 - probs, gamma)
        loss = -alpha * focal_weight * true_dist * log_probs

        return loss.sum(dim=1).mean()
