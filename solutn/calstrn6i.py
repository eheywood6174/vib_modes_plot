import numpy as np

def calstrn6i(eta,neta,Jaci):
    """
    Computes the 3 in-plane strains at the point (eta,neta)
    for EACH one of the 12 possible in-plane displacement functions.
    <strns_i> is a (12 x 3) matrix.
    This is a 6-noded triangular element has nodes in the order...
                                               3
                                               5   6
                                               1   4   2
    Jaci = [Deta/Dx    Deta/Dy
            Dneta/Dx   Dneta/Dy]
    The shape functions are [  ( eta+neta)*( eta+neta+1)/2;
                               (1+ eta)*eta/2             ;
                               (1+neta)*neta/2            ;
                              -(1-eta^2)*neta             ;
                              -eta*(1-neta^2)             ;
                               (1+eta)*(1+neta)           ];
    
    The displacement coordinates are u,v and they are in groups for
    each node i.e. {1x, 1y, 2x, 2y, 3x, ...}
    """

    Values = np.array([(eta+neta)*(eta+neta+1)/2,
                       (1+eta)*eta/2,
                       (1+neta)*neta/2,
                       -(eta+neta)*(1+eta),
                       -(eta+neta)*(1+neta),
                       (1+eta)*(1+neta)])
    
    D_by_D_eta = np.array([eta+neta+0.5,
                           0.5+eta,
                           0.0,
                           -(1+2*eta+neta),
                           -(1+neta),
                           (1+neta)])
    
    D_by_D_neta = np.array([eta+neta+0.5,
                            0.0,
                            0.5+neta,
                            -(1+eta),
                            -(1+2*neta+eta),
                            (1+eta)])
    
    DN = np.columnstack([D_by_D_eta, D_by_D_neta])
    D_by_D_x = DN @ Jaci[:,0]
    D_by_D_y = DN @ Jaci[:,1]

    strns_i = np.zeros([12,3])
    irange = np.arange(0,11,2) #The subrange of all "x" DoFs
    jrange = np.arange(1,12,2) #The subrange of all "y" DoFs

    #Deal with all the "x" DoFs
    strns_i[irange,0] = D_by_D_x
    strns_i[irange,2] = D_by_D_y

    #Deal with all the "y" DoFs
    strns_i[jrange,1] = D_by_D_y
    strns_i[jrange,2] = D_by_D_x

    return strns_i