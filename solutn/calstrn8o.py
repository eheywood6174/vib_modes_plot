import numpy as np

def calstrn8o(eta, neta, Jaci):
    # --- calstrn8o ---
    # Computes the 5 "out-of-plane" strains at the point (eta,neta)     |
    # for EACH one of the 24 possible out-of-plane displ. functions.    |
    # <strns_o> is a (24 x 5) matrix.                                   |
    # This 8-noded quadrilateral element has nodes in the order  ...    |
    #                                    3   8   4                      |
    #                                    6       7                      |
    #                                    1   5   2                      |
    # Jaci = [ Deta/Dx  Deta/Dy  ;                                      |
    #          Dneta/Dx Dneta/Dy ]                                      |
    # Shape functions are :: [ (-(1- eta)*(1-neta)*( eta+neta+1)/4.0) ; |
    #                         -(1+ eta)*(1-neta)*(-eta+neta+1)/4.0    ; |
    #                         -(1- eta)*(1+neta)*( eta-neta+1)/4.0    ; |
    #                         -(1+ eta)*(1+neta)*(-eta-neta+1)/4.0    ; |
    #                          (1- eta^2) * (1-neta)  /2.0            ; |
    #                          (1- eta ) * (1-neta^2) /2.0            ; |
    #                          (1+ eta ) * (1-neta^2) /2.0            ; |
    #                          (1- eta^2) * (1+neta)  /2.0            ];|
    #                                                                   |
    # The displacement coordinates are w,alpha,beta and they are        |
    # in groups for each node .. i.e. {1z, 1a, 1b, 2z, 2a, 2b, .. }.    |
    #                                                                   |
    # NOTE : strns_o = [d/dz(Exx); d/dz(Eyy);  d/dz(Exy);  Exz; Eyz];   |
    #                  (where "z" is the coordinate through the plate)  |
    # with d/dz(Exx) =  d_beta/d_x                                      |
    #  and d/dz(Eyy) = -d_alpha/d_y                                     |
    #  and d/dz(Exy) = -d_alpha/d_x + d_beta/d_y                        |
    #  and       Exz = dw/dx + beta                                     |
    #  and       Eyz = dw/dy - alpha                                    |
    # ------------------------------------------------------------------|
 
    Values = np.array([
        -(1 - eta)*(1 - neta)*( eta + neta + 1)/4.0,
        -(1 + eta)*(1 - neta)*(-eta + neta + 1)/4.0,
        -(1 - eta)*(1 + neta)*( eta - neta + 1)/4.0,
        -(1 + eta)*(1 + neta)*(-eta - neta + 1)/4.0,
         (1 - eta**2) * (1 - neta)   / 2.0,
         (1 - eta   ) * (1 - neta**2) / 2.0,
         (1 + eta   ) * (1 - neta**2) / 2.0,
         (1 - eta**2) * (1 + neta)   / 2.0,
    ])
 
    D_by_D_eta = np.array([
        ( (1 - neta)*( eta + neta + 1) - ((1 - eta)*(1 - neta)) ) / 4.0,
        (-(1 - neta)*(-eta + neta + 1) + ((1 + eta)*(1 - neta)) ) / 4.0,
        ( (1 + neta)*( eta - neta + 1) - ((1 - eta)*(1 + neta)) ) / 4.0,
        (-(1 + neta)*(-eta - neta + 1) + ((1 + eta)*(1 + neta)) ) / 4.0,
        -2*eta*(1 - neta) / 2.0,
        -(1 - neta**2) / 2.0,
         (1 - neta**2) / 2.0,
        -2*eta*(1 + neta) / 2.0,
    ])
 
    D_by_D_neta = np.array([
        ( (1 - eta)*(neta +  eta + 1) - ((1 - neta)*(1 - eta)) ) / 4.0,
        ( (1 + eta)*(neta -  eta + 1) - ((1 - neta)*(1 + eta)) ) / 4.0,
        (-(1 - eta)*( eta - neta + 1) + ((1 + neta)*(1 - eta)) ) / 4.0,
        (-(1 + eta)*(-eta - neta + 1) + ((1 + neta)*(1 + eta)) ) / 4.0,
         -(1 - eta**2) / 2.0,
         -2*neta*(1 - eta) / 2.0,
         -2*neta*(1 + eta) / 2.0,
          (1 - eta**2) / 2.0,
    ])
 
    D_by_D_x = np.column_stack([D_by_D_eta, D_by_D_neta]) @ Jaci[:, 0]
    D_by_D_y = np.column_stack([D_by_D_eta, D_by_D_neta]) @ Jaci[:, 1]
 
    strns_o = np.zeros((24, 5))
    irange = np.arange(0, 24, 3)    # The subrange of all "z" DoFs
    jrange = np.arange(1, 24, 3)    # The subrange of all "a" DoFs
    krange = np.arange(2, 24, 3)    # The subrange of all "b" DoFs
 
    # --- Deal with all the "w" DoFs.
    strns_o[irange, 3] = D_by_D_x    # Shear strain Exz
    strns_o[irange, 4] = D_by_D_y    # Shear strain Eyz
 
    # --- Deal with all the "a" DoFs.
    strns_o[jrange, 1] = -D_by_D_y
    strns_o[jrange, 2] = -D_by_D_x
    strns_o[jrange, 4] = -Values
 
    # --- Deal with all the "b" DoFs.
    strns_o[krange, 0] =  D_by_D_x
    strns_o[krange, 2] =  D_by_D_y
    strns_o[krange, 3] =  Values
 
    return strns_o
