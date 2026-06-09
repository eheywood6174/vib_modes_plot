import numpy as np

def caldisp6i(eta,neta):
    """
    Computes 2 displacements at (eta,neta) given unity value          |
    for each one of the 12 shape functions                            |
    {1x,1y,2x,2y,3x,3y,4x,4y,5x,5y,6x,6y}                             |
    and arranges the result in a (12 x 2) matrix, <disps_xy> .        |
    The transpose of this matrix is used directly to find displacemts |
    at the (Gauss) point (eta,neta) given the 12 nodal displacements. |
                                                                      |
    This is for the 6-noded triangular element           3            |
    (in-plane motions only)                              5   6        |
                                                         1   4   2    |
    Nodes in reference space are defined at                           |
    (-1,-1), ( 1,-1), (-1, 1), ( 0,-1), (-1, 0), ( 0, 0)              |
    """
    
    Values = np.array([
        (eta+neta)*(eta+neta+1)/2,
        (1+eta)*eta/2,
        (1+neta)*neta/2,
        -(eta+neta)*(1+eta),
        -(eta+neta)*(1+neta),
        (1+eta)*(1+neta)
    ])

    disps_xy = np.zeros([12,2]) #Initialise matrix
    irange = np.arange(0, 11, 2) #Subrange of "x" DoFs
    jrange = np.arange(1, 12, 2) #Subrange of "y" DoFs

    disps_xy[irange,0] = Values
    disps_xy[jrange,1] = Values

    return disps_xy