import numpy as np

def caldisp3i(eta, neta):
    """
    Computes two displacements at (eta,neta) given unity value
    for each one of the six shape functions {1x,1y,2x,2y,3x,3y}
    and arranges the result in a (6x2) matrix, <disps_xy>. The
    transpose of this matrix is used directly to find displacements
    at the (Gauss) point (eta,neta) given the six nodal displacements.

    This is for the three-noded triangular element          3
    (in-place motions only)                                 1   2
    Nodes in reference space are defined at (-1,-1), (1,-1), (-1,1)
    """
    Values = np.array([-(eta+neta), 1+eta, 1+neta]) / 2.0

    disps_xy = np.zeros([6,2]) #Initialise the matrix
    irange = np.arange(0,5,2) #The subrange of all "x" DoFs
    jrange = np.arange(1,6,2) #The subrange of all "y" DoFs

    disps_xy[irange,0] = Values
    disps_xy[jrange,1] = Values

    return disps_xy