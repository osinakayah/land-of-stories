import math

def get_lr(t, warmup_steps, total_steps, max_lr, min_lr):
    if t < warmup_steps:
        return (t / warmup_steps) * max_lr
    else:
        progress = (t - warmup_steps)/(total_steps-warmup_steps)
        progress = min(progress, 1)
        angle = progress * math.pi

        return min_lr + (max_lr - min_lr) * (
            (1 + math.cos(angle)) / 2
        )