import numpy as np

def calstrn4i(eta,neta,Jaci):
    """
    Computes the 3 in-place strains at the point (eta,neta)
    for EACH one of the 8 possible in-plane displacement functions.
    % <strns_i> is a (8 x 3) matrix.                                    |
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
    The displacement coordinates are u,v and they are in groups for   |
    each node .. i.e. {1x, 1y, 2x, 2y, 3x, .. }.                      |
                                                                  |
    NOTE : strns_i = [Exx; Eyy; Exy];                                 | 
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

    strns_i = np.zeros([8,3])
    irange = np.arange(0, 7, 2) #Subrange of all "x" DoFs
    jrange = np.arange(1, 8, 2) #Subrange of all "y" DoFs

    #Deal with all the "x" DoFs
    strns_i[irange,0] = D_by_D_x
    strns_i[irange,2] = D_by_D_y

    #Deal with all the "y" DoFs
    strns_i[jrange,1] = D_by_D_y
    strns_i[jrange,2] = D_by_D_x

    return strns_i