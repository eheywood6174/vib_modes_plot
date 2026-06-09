import numpy as np

def calstrn6o(eta,neta,Jaci):
    """
    Computes the 5 "out-of-plane" strains at the point (eta,neta)     |
    for EACH one of the 18 possible out-of-plane displ. functions.    |
    <strns_o> is a (18 x 5) matrix.                                   |
    This 6-noded triangular element has nodes in the order  ...       |
                                       3                              |
                                       5   6                          |
                                       1   4   2                      |
    Jaci = [ Deta/Dx  Deta/Dy  ;                                      |
             Dneta/Dx Dneta/Dy ]                                      |
    The shape functions are :: [  ( eta+neta)*( eta+neta+1)/2;        |
                                  (1+ eta)*eta/2             ;        |
                                  (1+neta)*neta/2            ;        |
                                 -(1-eta^2)*neta             ;        |
                                 -eta*(1-neta^2)             ;        |
                                  (1+eta)*(1+neta)           ];       |
                                                                      |
    The displacement coordinates are w,alpha,beta and they are        |
    in groups for each node .. i.e. {1z, 1a, 1b, 2z, 2a, 2b, .. }.    |
                                                                      |
    NOTE : strns_o = [d/dz(Exx); d/dz(Eyy);  d/dz(Exy);  Exz; Eyz];   |
                     (where "z" is the coordinate through the plate)  |
    with d/dz(Exx) =  d_beta/d_x                                      |
    and d/dz(Eyy) = -d_alpha/d_y                                      |
    and d/dz(Exy) = -d_alpha/d_x + d_beta/d_y                         |
    and       Exz = dw/dx + beta                                      |
    and       Eyz = dw/dy - alpha                                     |
    """

    Values = np.array([(eta+neta)*(eta+neta+1)/2,
                       (1+eta)*(eta/2),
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
                            1+eta])
    
    DN = np.columnstack([D_by_D_eta,D_by_D_neta])
    D_by_D_x = DN @ Jaci[:,0]
    D_by_D_y = DN @ Jaci[:,1]

    strns_o = np.zeros([18,5])
    irange = np.arange(0,16,3) #Subrange of all "z" DoFs
    jrange = np.arange(1,17,3) #Subrange of all "a" DoFs
    krange = np.arange(2,18,3) #Subrange of all "b" DoFs

    #Deal with all the "z" DoFs
    strns_o[irange,3] = D_by_D_x
    strns_o[irange,4] = D_by_D_y

    #Deal with all "a" DoFs
    strns_o[jrange,1] = -D_by_D_y
    strns_o[jrange,2] = -D_by_D_x
    strns_o[jrange,4] = -Values

    #Deal with all "b" DoFs
    strns_o[krange,0] = D_by_D_x
    strns_o[krange,2] = D_by_D_y
    strns_o[krange,3] = Values

    return strns_o