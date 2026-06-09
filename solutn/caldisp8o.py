import numpy as np

def caldisp8o(eta, neta):
    # --- caldisp8o ---
    # Computes 3 displacements at (eta,neta) given unity value          |
    # for each one of the 24 shape functions                            |
    # {1z, 1a, 1b, 2z, 2a, 2b, 3z, 3a, 3b, 4z, 4a, 4b, ... 8z, 8a, 8b}  |
    # and arranges the result in a (24 x 3) matrix, <disps_zab> .       |
    # The transpose of this matrix is used directly to find displacemts |
    # at the (Gauss) point (eta,neta) given the 24 nodal displacements. |
    #                                                                   |
    # This is for the 8-noded quadrilateral element      3   8   4      |
    # (out-of-plane motions only)                        6       7      |
    #                                                    1   5   2      |
    # Nodes in reference space are defined at                           |
    # (-1,-1), (1,-1), (-1,1), (1,1), (0,-1), (-1,0), (1,0), (0,1)      |
    #          disps_zab = caldisp8o(eta,neta)                          |
    # -------------------------------------------------------------------
    Values = np.array([
        -(1 - eta)*(1 - neta)*( eta + neta + 1)/4.0,
        -(1 + eta)*(1 - neta)*(-eta + neta + 1)/4.0,
        -(1 - eta)*(1 + neta)*( eta - neta + 1)/4.0,
        -(1 + eta)*(1 + neta)*(-eta - neta + 1)/4.0,
         (1 - eta**2) * (1 - neta)   / 2.0,
         (1 - eta   ) * (1 - neta**2) / 2.0,
         (1 + eta   ) * (1 - neta**2) / 2.0,
         (1 - eta**2) * (1 + neta)   / 2.0,
    ])
 
    disps_zab = np.zeros((24, 3))  # Initialise the matrix.
    irange = np.arange(0, 24, 3)   # The subrange of all "x" DoFs
    jrange = np.arange(1, 24, 3)   # The subrange of all "y" DoFs
    krange = np.arange(2, 24, 3)   # The subrange of all "z" DoFs
 
    disps_zab[irange, 0] = Values
    disps_zab[jrange, 1] = Values
    disps_zab[krange, 2] = Values
 
    return disps_zab
