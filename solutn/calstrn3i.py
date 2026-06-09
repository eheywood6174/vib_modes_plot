import numpy as np

def calstrn3i(eta, neta, Jaci):
    """
    Computes the 3 in-plane strains at the point (eta, neta)
    for EACH one of the 6 possible in-plane displacement functions.
    Returns strns_i, a (6 x 3) matrix.

    This 3-noded triangular element has nodes in the order:
                                3
                                1       2
    Nodal coordinates are (-1,-1), (1,-1) and (-1,1).

    Jaci = [ Deta/Dx  Deta/Dy  ;
             Dneta/Dx Dneta/Dy ]

    Shape functions: [ -(eta+neta), (1+eta), (1+neta) ] / 2

    Displacement coordinates are u,v grouped per node: {1x, 1y, 2x, 2y, 3x, 3y}

    NOTE: strns_i columns = [Exx, Eyy, Exy]
    """
    Values = np.array([-1*(eta+neta), 1+eta, 1+neta]) / 2.0

    D_by_D_eta  = np.array([-1, 1, 0]) / 2.0
    D_by_D_neta = np.array([-1, 0, 1]) / 2.0

    DN = np.column_stack([D_by_D_eta, D_by_D_neta])

    D_by_D_x = DN @ Jaci[:, 0]
    D_by_D_y = DN @ Jaci[:, 1]

    strns_i = np.zeros((6, 3))

    irange = np.arange(0, 6, 2) #The subrange of all "x" DoFs
    jrange = np.arange(1, 6, 2) #The subrange of all "y" DOFs

    #Deal with all the "x" DoFs
    strns_i[irange, 0] = D_by_D_x
    strns_i[irange, 2] = D_by_D_y

    #Deal with all the "y" DoFs
    strns_i[jrange, 1] = D_by_D_y
    strns_i[jrange, 2] = D_by_D_x

    return strns_i