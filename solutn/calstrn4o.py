import numpy as np

def calstrn4o(eta,neta,Jaci):
    """
    Computes the 5 "out-of-plane" strains at the point (eta,neta)     |
    for EACH one of the 12 possible out-of-plane displ. functions.    |
    <strns_o> is a (12 x 5) matrix.                                   |
    This 4-noded quadrilateral element has nodes in the order  ...    |
                                     3       4                      |
                                                                    |
                                     1       2                      |
    Jaci = [ Deta/Dx  Deta/Dy  ;                                      |
           Dneta/Dx Dneta/Dy ]                                      |
    The shape functions are :: [ (1-eta)*(1-neta) ;                   |
                               (1+eta)*(1-neta) ;                   |
                               (1-eta)*(1+neta) ;                   |
                               (1+eta)*(1+neta) ]/4.0;              |
                                                                    |
    The displacement coordinates are w,alpha,beta and they are        |
    in groups for each node .. i.e. {1z, 1a, 1b, 2z, 2a, 2b, .. }.    |
                                                                    |
    NOTE : strns_o = [d/dz(Exx); d/dz(Eyy);  d/dz(Exy);  Exz; Eyz];   |
                   (where "z" is the coordinate through the plate)  | 
    with d/dz(Exx) =  d_beta/d_x                                      |
    and d/dz(Eyy) = -d_alpha/d_y                                     |
    and d/dz(Exy) = -d_alpha/d_x + d_beta/d_y                        |
    and       Exz = dw/dx + beta                                     |
    and       Eyz = dw/dy - alpha                                    |
    """
    Values = np.array([
        (1-eta)*(1-neta),
        (1+eta)*(1-neta),
        (1-eta)*(1+neta),
        (1+eta)*(1+neta)
    ]) / 4.0

    D_by_D_eta = np.array([
        -(1-neta),
        (1-neta),
        -(1+neta),
        (1+neta)
    ]) / 4

    D_by_D_neta = np.array([
        -(1-eta),
        -(1+eta),
        (1-eta),
        (1+eta)
    ]) / 4.0

    DN = np.column_stack([D_by_D_eta, D_by_D_neta])
    D_by_D_x = DN @ Jaci[:,0]
    D_by_D_y = DN @ Jaci[:,1]

    strns_o = np.zeros([12,5])
    irange = np.arange(0, 10, 3) #Subrange of all "z" DoFs
    jrange = np.arange(1, 11, 3) #Subrange of all "a" DoFs
    krange = np.arange(2, 12, 3) #Subrange of all "b" DoFs

    #Deal with "z" DoFs
    strns_o[irange,3] = D_by_D_x
    strns_o[irange,4] = D_by_D_y

    #Deal with "a" DoFs
    strns_o[jrange,1] = -D_by_D_y
    strns_o[jrange,2] = -D_by_D_x
    strns_o[jrange,4] = -Values

    #Deal with "b" DoFs
    strns_o[krange,0] = D_by_D_x
    strns_o[krange,2] = D_by_D_y
    strns_o[krange,3] = Values

    return strns_o