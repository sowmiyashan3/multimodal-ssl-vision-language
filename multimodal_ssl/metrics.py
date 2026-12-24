"""Retrieval metrics where query i has exactly one correct result, item i."""
import torch


def compute_ranks(query_embeds, item_embeds, chunk_size=1024):
    """Return the 0-based rank of the correct item for every query.

    Exact ties count in favor of the query, because the dataset contains
    a few identical captions and any copy is a correct match.
    """
    ranks = []
    for start in range(0, len(query_embeds), chunk_size):
        sim = query_embeds[start:start + chunk_size] @ item_embeds.t()
        rows = torch.arange(len(sim))
        target = sim[rows, rows + start].unsqueeze(1)
        ranks.append((sim > target).sum(dim=1))
    return torch.cat(ranks)


def retrieval_metrics(query_embeds, item_embeds):
    ranks = compute_ranks(query_embeds, item_embeds).double()
    dcg = 1.0 / torch.log2(ranks + 2)
    return {
        "Recall@1": (ranks < 1).double().mean().item(),
        "Recall@5": (ranks < 5).double().mean().item(),
        "Recall@10": (ranks < 10).double().mean().item(),
        # With one relevant item per query, average precision is 1 / position
        "mAP": (1.0 / (ranks + 1)).mean().item(),
        "nDCG@10": torch.where(ranks < 10, dcg, torch.zeros_like(dcg)).mean().item(),
    }


def print_metrics(title, metrics):
    print(title)
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
