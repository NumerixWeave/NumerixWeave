# %%
import os
import sys

import taichi as ti

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# %%
@ti.data_oriented
class Boxelize:
    def __init__(self, default_fp):
        self.default_fp = default_fp
        """
        This class is aimed at creating a boxelized version of the input data
        and follows the paper :FFT-based homogenization at finite strains using composite boxels (ComBo)
        by  Sanath Keshav , Felix Fritzen , Matthias Kabel
        """
        self.vec3 = ti.types.vector(3, self.default_fp)
        self.mat3 = ti.types.matrix(3, 3, self.default_fp)
