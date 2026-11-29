# %%
import numpy as np


# %%
def convert_weave(array_path):
    """Convert a TexGen voxel array (``.npy``) to a 0/1 phase array."""
    array = np.load(array_path)

    array[array > 0] = 1

    return array
