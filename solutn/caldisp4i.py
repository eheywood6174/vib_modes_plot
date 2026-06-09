import numpy as np

def caldisp4i(eta,neta):
    """
    Computes 2 displacements at (eta,neta) given unity value          |
    for each one of the 8 shape functions {1x,1y,2x,2y,3x,3y,4x,4y}   |
    and arranges the result in a (8 x 2) matrix, <disps_xy> .         |
    The transpose of this matrix is used directly to find displacemts |
    at the (Gauss) point (eta,neta) given the 8 nodal displacements.  |
                                                                      |
    This is for the 4-noded quadrilateral element        3   4        |
    (in-plane motions only)                              1   2        |
    Nodes in reference space are defined at                           |
    (-1,-1), ( 1,-1), (-1, 1), ( 1, 1)                                |
    """
    
    Values = np.array([
        (1-eta)*(1-neta),
        (1+eta)*(1-neta),
        (1-eta)*(1+neta),
        (1+eta)*(1+neta)
    ]) / 4.0

    disps_xy = np.zeros([8,2]) #Initialise matrix
    irange = np.arange(0, 7, 2) #Subrange of "x" DoFs
    jrange = np.arange(1, 8, 2) #Subrange of "y" DoFs

    disps_xy[irange,0] = Values
    disps_xy[jrange,1] = Values

    return disps_xy