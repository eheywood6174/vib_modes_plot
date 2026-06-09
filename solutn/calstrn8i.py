import numpy as np

def calstrn8i(eta, neta, Jaci):
    # --- calstrn8i ---
    # Computes the 3 in-plane strains at the point (eta,neta)           |
    # for EACH one of the 16 possible in-plane displacement functions.  |
    # <strns_i> is a (16 x 3) matrix.                                   |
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
    # The displacement coordinates are u,v and they are in groups for   |
    # each node .. i.e. {1x, 1y, 2x, 2y, 3x, .. }.                      |
    #                                                                   |
    # NOTE : strns_i = [Exx; Eyy; Exy];                                 |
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
 
    strns_i = np.zeros((16, 3))
    irange = np.arange(0, 16, 2)    # The subrange of all "x" DoFs
    jrange = np.arange(1, 16, 2)    # The subrange of all "y" DoFs
 
    # --- Deal with all the "x" DoFs.
    strns_i[irange, 0] = D_by_D_x
    strns_i[irange, 2] = D_by_D_y
 
    # --- Deal with all the "y" DoFs.
    strns_i[jrange, 1] = D_by_D_y
    strns_i[jrange, 2] = D_by_D_x
 
    return strns_i
