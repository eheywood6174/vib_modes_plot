import numpy as np

def calstrn3o(eta, neta, Jaci):
    """
    Computes the 5 "out-of-plane strains" at the point (eta, neta)
    for EACH one of the 9 possible out-of-plane displacement functions.
    Returns strns_o, a (9 x 5) matrix.

    This 3-noded triangular element has nodes in the order:
                                3
                                1       2
    Nodal coordinates are (-1,-1), (1,-1) and (-1,1).

    Jaci = [ Deta/Dx  Deta/Dy  ;
             Dneta/Dx Dneta/Dy ]

    Shape functions: [ -(eta+neta), (1+eta), (1+neta) ] / 2

    Displacement coordinates are w, alpha, beta grouped per node:
        {1z, 1a, 1b, 2z, 2a, 2b, 3z, 3a, 3b}

    NOTE: strns_o columns = [d/dz(Exx), d/dz(Eyy), d/dz(Exy), Exz, Eyz]
        where:
            d/dz(Exx) =  d_beta/d_x
            d/dz(Eyy) = -d_alpha/d_y
            d/dz(Exy) = -d_alpha/d_x + d_beta/d_y
                  Exz =  dw/dx + beta
                  Eyz =  dw/dy - alpha
    """

    Values      = np.array([-(eta + neta), (1 + eta), (1 + neta)]) / 2.0  
    D_by_D_eta  = np.array([-1, 1, 0]) / 2.0                              
    D_by_D_neta = np.array([-1, 0, 1]) / 2.0                              

    DN = np.column_stack([D_by_D_eta, D_by_D_neta])  

    D_by_D_x = DN @ Jaci[:, 0]
    D_by_D_y = DN @ Jaci[:, 1]

    strns_o = np.zeros((9, 5))

    irange = np.arange(0, 9, 3)  #The subrange of all "z" DoFs
    jrange = np.arange(1, 9, 3)  #The subrange of all "a" DoFs
    krange = np.arange(2, 9, 3)  #The subrange of all "b" DoFs

    #Deal with all the "w" DoFs
    strns_o[irange, 3] = D_by_D_x #Shear strain Exz
    strns_o[irange, 4] = D_by_D_y #Shear strain Eyz

    #Deal with all the "a" DoFs
    strns_o[jrange, 1] = -D_by_D_y
    strns_o[jrange, 2] = -D_by_D_x
    strns_o[jrange, 4] = -Values

    #Deal with all the "b" DoFs
    strns_o[krange, 0] =  D_by_D_x
    strns_o[krange, 2] =  D_by_D_y
    strns_o[krange, 3] =  Values
    return strns_o