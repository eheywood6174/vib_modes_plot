import numpy as np

def caldisp4o(eta,neta):
    """
    Computes 3 displacements at (eta,neta) given unity value          |
    for each one of the 12 shape functions                            |
    {1z,1a,1b,2z,2a,2b,3z,3a,3b,4z,4a,4b}                             |
    and arranges the result in a (12 x 3) matrix, <disps_zab> .       |
    The transpose of this matrix is used directly to find displacemts |
    at the (Gauss) point (eta,neta) given the 12 nodal displacements. |
                                                                      |
    This is for the 4-noded quadrilateral element        3   4        |
    (out-of-plane motions only)                          1   2        |
    Nodes in reference space are defined at                           |
    (-1,-1), ( 1,-1), (-1, 1), ( 1, 1)                                |
    """
    
    Values = np.array([
        (1-eta)*(1-neta),
        (1+eta)*(1-neta),
        (1-eta)*(1+neta),
        (1+eta)*(1+neta)
    ]) / 4.0

    disps_zab = np.zeros([12,3]) #Initialise matrix
    irange = np.arange(0, 10, 3) #Subrange of "z" DoFs
    jrange = np.arange(1, 11, 3) #Subrange of "a" DoFs
    krange = np.arange(2, 12, 3) #Subrange of "b" DoFs

    disps_zab[irange,0] = Values
    disps_zab[jrange,1] = Values
    disps_zab[krange,2] = Values
    
    return disps_zab