"""Disclosure of what CTGAN was actually trained with and how its training behaved."""
import pandas as pd

CTGAN_EXPLAINER_MD = """
**What CTGAN does (Xu et al., 2019).** CTGAN is a conditional generative adversarial network for tabular data.
1. *Mode-specific normalisation:* each numerical column is modelled as a mixture of Gaussians, so a value is stored
   as "which mode" plus "position inside that mode". This lets it learn multi-peaked distributions.
2. *Conditional generator with training-by-sampling:* during training, categories are sampled evenly so rare
   categories are not ignored.
3. *Critic with gradient penalty (Wasserstein loss) and PacGAN packing:* the critic judges groups of `pac` records
   at a time, which discourages the generator from repeating a few records (mode collapse).

**What cannot be read from it.** The learned weights are not interpretable, and the loss values below do **not**
measure data quality or privacy. They only show whether training was stable. This is why the framework judges CTGAN
by its outputs (utility and privacy measured on the synthetic data) and against transparent reference generators,
never by trusting its internals.
"""


def ctgan_parameters(model):
    """Every setting the synthesizer holds, including defaults you did not choose."""
    try:
        return dict(model.get_parameters())
    except Exception:
        return {}


def ctgan_loss_table(model):
    """Per-epoch generator and discriminator loss (None if unavailable)."""
    try:
        table = model.get_loss_values()
        return pd.DataFrame(table) if table is not None and len(table) else None
    except Exception:
        return None
