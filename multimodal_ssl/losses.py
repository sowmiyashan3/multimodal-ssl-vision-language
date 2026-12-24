"""Contrastive loss used to align images and captions."""
import torch
import torch.nn.functional as F


def contrastive_loss(image_embeds, text_embeds, logit_scale):
    """Symmetric InfoNCE: matching pairs sit on the diagonal of the logits."""
    logits = logit_scale.exp() * image_embeds @ text_embeds.t()
    labels = torch.arange(len(logits), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return (loss_i + loss_t) / 2
