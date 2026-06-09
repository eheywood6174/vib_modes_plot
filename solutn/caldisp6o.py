import numpy as np

def caldisp6o(eta,neta):
    """
    Computes 3 displacements at (eta,neta) given unity value          |
    for each one of the 18 shape functions                            |
    {1z,1a,1b,2z,2a,2b,3z,3a,3b,4z,4a,4b,5z,5a,5b,6z,6a,6b}                             |
    and arranges the result in a (18 x 3) matrix, <disps_zab> .       |
    The transpose of this matrix is used directly to find displacemts |
    at the (Gauss) point (eta,neta) given the 18 nodal displacements. |
                                                                      |
    This is for the 4-noded quadrilateral element        3            |
    (out-of-plane motions only)                          5   6        |
                                                         1   4   2    |
    Nodes in reference space are defined at                           |
    (-1,-1), ( 1,-1), (-1, 1), ( 1, 1), (-1, 0), (0, 0)               |
    """
    
    Values = np.array([
        (eta+neta)*(eta+neta+1)/2,
        (1+eta)*eta/2,
        (1+neta)*neta/2
        -(eta+neta)*(1+eta),
        -(eta+neta)*(1+neta),
        (1+eta)*(1+neta)
    ])

    disps_zab = np.zeros([18,3]) #Initialise matrix
    irange = np.arange(0, 16, 3) #Subrange of "z" DoFs
    jrange = np.arange(1, 17, 3) #Subrange of "a" DoFs
    krange = np.arange(2, 18, 3) #Subrange of "b" DoFs

    disps_zab[irange,0] = Values
    disps_zab[jrange,1] = Values
    disps_zab[krange,2] = Values
    
    return disps_zab