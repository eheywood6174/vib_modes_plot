import numpy as np

def caldisp3o(eta, neta):
    """
    Computes 3 displacements at (eta,neta) given unity value
    for each one of the 9 shape functions {1z,1a,1b,2z,2a,2b,3z,3a,3b}
    and arranges the result in a (9x3) matrix, <disps_zab>. The
    transpose of this matrix is used directly to find displacements
    at the (Gauss) point (eta,neta) given the 9 nodal displacements.

    This is for the 3-noded triangular element           3
    (out-of-plane motions only)                          1   2
    Nodes in reference space are defined at (-1,-1), (1,-1), (-1,1)
    """
    Values = np.array([-(eta+neta), 1+eta, 1+neta]) / 2.0

    disps_zab = np.zeros((9, 3)) # Initialise the matrix
    irange = np.arange(0, 7, 3) # The subrange of all "z" DoFs
    jrange = np.arange(1, 8, 3) # The subrange of all "alpha" DoFs
    krange = np.arange(2, 9, 3) # The subrange of all "beta"  DoFs

    disps_zab[irange, 0] = Values
    disps_zab[jrange, 1] = Values
    disps_zab[krange, 2] = Values

    return disps_zab