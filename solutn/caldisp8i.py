import numpy as np

def caldisp8i(eta, neta):
    # --- caldisp8i ---
    # Computes 2 displacements at (eta,neta) given unity value          |
    # for each one of the 16 shape functions                            |
    # {1x,1y,2x,2y,3x,3y,4x,4y,5x,5y,6x,6y,7x,7y,8x,8y}                 |
    # and arranges the result in a (16 x 2) matrix, <disps_xy> .        |
    # The transpose of this matrix is used directly to find displacemts |
    # at the (Gauss) point (eta,neta) given the 16 nodal displacements. |
    #                                                                   |
    # This is for the 8-noded quadrilateral element      3   8   4      |
    # (in-plane motions only)                            6       7      |
    #                                                    1   5   2      |
    # Nodes in reference space are defined at                           |
    # (-1,-1), (1,-1), (-1,1), (1,1), (0,-1), (-1,0), (1,0), (0,1)      |
    #            disps_xy = caldisp8i(eta,neta)                         |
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
 
    disps_xy = np.zeros((16, 2))   # Initialise the matrix.
    irange = np.arange(0, 16, 2)   # The subrange of all "x" DoFs
    jrange = np.arange(1, 16, 2)   # The subrange of all "y" DoFs
 
    disps_xy[irange, 0] = Values
    disps_xy[jrange, 1] = Values
 
    return disps_xy
