import torch
import torch.nn.functional as F


def augment_CIFAR10_batch(batch_x, padding=4, flip_probability=0.5):
    """Random crop and horizontal flip on a normalized [B, 3, 32, 32] batch.

    Matches distil_new/distil/utils/augmentation.py: reflect pad, then crop, then flip.
    """
    if batch_x.dim() != 4:
        raise ValueError("batch_x must have shape [B, 3, 32, 32]")

    batch_size, channels, height, width = batch_x.shape

    if channels != 3 or height != 32 or width != 32:
        raise ValueError("CIFAR10 augmentation expects [B, 3, 32, 32]")

    padded_x = F.pad(batch_x, pad=(padding, padding, padding, padding), mode='reflect')

    top_offsets = torch.randint(0, 2 * padding + 1, (batch_size,), device=batch_x.device)
    left_offsets = torch.randint(0, 2 * padding + 1, (batch_size,), device=batch_x.device)

    row_indices = (
        top_offsets.view(batch_size, 1, 1, 1)
        + torch.arange(height, device=batch_x.device).view(1, 1, height, 1)
    )
    row_indices = row_indices.expand(batch_size, channels, height, padded_x.size(3))
    cropped_x = padded_x.gather(dim=2, index=row_indices)

    column_indices = (
        left_offsets.view(batch_size, 1, 1, 1)
        + torch.arange(width, device=batch_x.device).view(1, 1, 1, width)
    )
    column_indices = column_indices.expand(batch_size, channels, height, width)
    cropped_x = cropped_x.gather(dim=3, index=column_indices)

    flip_mask = torch.rand(batch_size, device=batch_x.device) < flip_probability
    flipped_x = torch.flip(cropped_x, dims=[3])
    augmented_x = torch.where(flip_mask.view(batch_size, 1, 1, 1), flipped_x, cropped_x)

    return augmented_x
