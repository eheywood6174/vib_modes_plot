import numpy as np

from calstrn8i import calstrn8i
from calstrn8o import calstrn8o
from caldisp8i import caldisp8i
from caldisp8o import caldisp8o

def elemat8_x(XNT, mprops, idiagno=0):
    # --- elemat8_x ---                                                 |
    # Computes the 48x48 mass and stiffness matrices                    |
    # for the quad. flat-plate element in the X-Y plane whose nodes     |
    # are in <XNT> (order.  ...    3   8   4                            |
    #                              6       7                            |
    #                              1   5   2  )                         |
    # The nodal coordinates are in "(X,Y)" form.                        |
    # <mprops> is a set of material properties. (Density, E, nu, t)     |
    #                                                                   |
    # <KT> is the usual element (elastic) stiffness matrix.             |
    # <MT> is the usual element mass matrix.                            |
    #                                                                   |
    # The element is derived as an "isoparametric" one.                 |
    # The shape functions are ::-(1- eta)*(1-neta)*( eta+neta+1)/4.0    |
    #                           -(1+ eta)*(1-neta)*(-eta+neta+1)/4.0    |
    #                           -(1- eta)*(1+neta)*( eta-neta+1)/4.0    |
    #                           -(1+ eta)*(1+neta)*(-eta-neta+1)/4.0    |
    #                            (1- eta^2) * (1-neta)   /2.0           |
    #                            (1- eta )  * (1-neta^2) /2.0           |
    #                            (1+ eta )  * (1-neta^2) /2.0           |
    #                            (1- eta^2) * (1+neta)   /2.0           |
    # ------------------------------------------------------------------|
    # The displacement coordinates are u,v,w,a,b,g.                     |
    # The strains are : [Ett; Err; Ezz; Erz; Ezt; Etr].                 |
    # ELEMAT8_x  uses  16 Gauss Points.                                 |
    # The coordinate vector for this element is set to                  |
    # {1u,1v,1w,1a,1b,1g, 2u,2v,2w,2a,2b,2g, ... }                      |
    # where {u,v,w} are translations in {x,y,z} directions resp. and    |
    # a,b,g are rotations about the  {x,y,z} directions resp.           |
    # No stiffness or mass is associated with rotns about normals.      |
    # ------------------------------------------------------------------|
 
    # --- GSSP contains eta,neta coordinates for gauss-points
    # --- as well as the coefficients associated with those points.
    # --- for integration over the square [(-1,-1),(1,-1),(-1,1),(1,1)].
 
    coors = np.array([0.861136311594053, 0.339981043584856])
    coefs = np.array([0.347854845137454, 0.652145154862546])
 
    GSSP = np.array([
        [-coors[0], -coors[0], coefs[0]*coefs[0]],
        [-coors[1], -coors[0], coefs[1]*coefs[0]],
        [ coors[1], -coors[0], coefs[1]*coefs[0]],
        [ coors[0], -coors[0], coefs[0]*coefs[0]],
        [-coors[0], -coors[1], coefs[0]*coefs[1]],
        [-coors[1], -coors[1], coefs[1]*coefs[1]],
        [ coors[1], -coors[1], coefs[1]*coefs[1]],
        [ coors[0], -coors[1], coefs[0]*coefs[1]],
        [-coors[0],  coors[1], coefs[0]*coefs[1]],
        [-coors[1],  coors[1], coefs[1]*coefs[1]],
        [ coors[1],  coors[1], coefs[1]*coefs[1]],
        [ coors[0],  coors[1], coefs[0]*coefs[1]],
        [-coors[0],  coors[0], coefs[0]*coefs[0]],
        [-coors[1],  coors[0], coefs[1]*coefs[0]],
        [ coors[1],  coors[0], coefs[1]*coefs[0]],
        [ coors[0],  coors[0], coefs[0]*coefs[0]],
    ])
 
    ngp = GSSP.shape[0]
 
    Rho = mprops[0]   # Density (kg/m3)
    E   = mprops[1]   # Young's modulus (N/m2).
    nu  = mprops[2]   # Poissons ratio
    th  = mprops[3]   # Element thickness (m)
 
    tx = (1/E) * np.array([[ 1.0, -nu],
                            [-nu,  1.0]])
    ty = np.linalg.inv(tx)
    Edg = np.mean(np.diag(ty))
    Eod = (ty[0, 1] + ty[1, 0]) / 2.0
    G   = E / (2 * (1 + nu))
 
    YMmat = np.array([[Edg, Eod, 0  ],
                      [Eod, Edg, 0  ],
                      [0,   0,   G  ]])   # This is for {Exx, Eyy, Exy}
 
    JMmat = np.array([[(Rho*th),           0,                    0              ],
                      [0,        (Rho*th**3)/12,                 0              ],
                      [0,                   0,        (Rho*th**3)/12            ]])   # This is for kinetic energy.
 
    # --- Initialise the in-plane and out-of-plane entries. ---
    K_ip  = np.zeros((16, 16));   K_oop = np.zeros((24, 24))
    M_ip  = np.zeros((16, 16));   M_oop = np.zeros((24, 24))
 
    for igp in range(ngp):                  # Step through the Gauss Points in turn
 
        eta  = GSSP[igp, 0];           neta = GSSP[igp, 1]
 
        tw = np.array([
            -(1 - eta)*(1 - neta)*( eta + neta + 1)/4.0,
            -(1 + eta)*(1 - neta)*(-eta + neta + 1)/4.0,
            -(1 - eta)*(1 + neta)*( eta - neta + 1)/4.0,
            -(1 + eta)*(1 + neta)*(-eta - neta + 1)/4.0,
             (1 - eta**2) * (1 - neta)  / 2.0,
             (1 - eta   ) * (1 - neta**2) / 2.0,
             (1 + eta   ) * (1 - neta**2) / 2.0,
             (1 - eta**2) * (1 + neta)  / 2.0,
        ])
 
        tx_vec = np.array([
            ( (1 - neta)*( eta + neta + 1) - ((1 - eta)*(1 - neta)) ) / 4.0,
            (-(1 - neta)*(-eta + neta + 1) + ((1 + eta)*(1 - neta)) ) / 4.0,
            ( (1 + neta)*( eta - neta + 1) - ((1 - eta)*(1 + neta)) ) / 4.0,
            (-(1 + neta)*(-eta - neta + 1) + ((1 + eta)*(1 + neta)) ) / 4.0,
            -2*eta*(1 - neta) / 2.0,
            -(1 - neta**2) / 2.0,
             (1 - neta**2) / 2.0,
            -2*eta*(1 + neta) / 2.0,
        ])
 
        ty_vec = np.array([
            ( (1 - eta)*(neta +  eta + 1) - ((1 - neta)*(1 - eta)) ) / 4.0,
            ( (1 + eta)*(neta -  eta + 1) - ((1 - neta)*(1 + eta)) ) / 4.0,
            (-(1 - eta)*( eta - neta + 1) + ((1 + neta)*(1 - eta)) ) / 4.0,
            (-(1 + eta)*(-eta - neta + 1) + ((1 + neta)*(1 + eta)) ) / 4.0,
             -(1 - eta**2) / 2.0,
             -2*neta*(1 - eta) / 2.0,
             -2*neta*(1 + eta) / 2.0,
              (1 - eta**2) / 2.0,
        ])
 
        Jaco = XNT.T @ np.column_stack([tx_vec, ty_vec])   # This is the Jacobian.
        DetJ = np.linalg.det(Jaco)                          # This is its determinant.
        #   sheeta = [eta  neta ],    Jacob = Jaco,     XNTTT = XNT
        Jaci = np.linalg.inv(Jaco)                          # Inverse of the Jacobian.
 
        factor = DetJ * GSSP[igp, 2]
 
        strns_i = calstrn8i(eta, neta, Jaci)    # Get a (16x3) matrix.
        strns_o = calstrn8o(eta, neta, Jaci)    # Get a (24x5) matrix.
        # Rows of <strns_i> and <strns_o> are element DoFs and Columns are "strains".
        # (see calstrn4i and calstrn4o for the definitions of these)
        disps_xy  = caldisp8i(eta, neta)        # In-plane displacements.
        disps_zab = caldisp8o(eta, neta)        # Out-of-plane displacements.
 
        # --- Now add the contributions to the system matrices. ---
        K_ip  = K_ip  + factor * (strns_i @ YMmat @ strns_i.T) * th
        K_oop = K_oop + factor * (strns_o[:, 0:3] @ YMmat @ strns_o[:, 0:3].T) * th**3 / 12
        K_oop = K_oop + factor * (strns_o[:, 3:5] * G @ strns_o[:, 3:5].T) * th
        M_ip  = M_ip  + factor * (Rho * th * disps_xy @ disps_xy.T)
        M_oop = M_oop + factor * (disps_zab @ JMmat @ disps_zab.T)
 
    # --- Make a check that rigid-body modes are OK.
    if idiagno == 2:
        eggs_K_ip = np.linalg.eigvals(K_ip)
        print("eggs_K_ip =", eggs_K_ip)
        V_RB_ip = np.zeros((16, 3))
        V_RB_ip[0:16:2, 0] += 1.0              # X-translation.
        V_RB_ip[1:16:2, 1] += 1.0              # Y-translation.
        V_RB_ip[0:16:2, 2] = -XNT[:, 1]       # Z-rotation.
        V_RB_ip[1:16:2, 2] =  XNT[:, 0]       # Z-rotation.
        RB_forces_ip = K_ip @ V_RB_ip
        print("RB_forces_ip =", RB_forces_ip)
        eggs_K_oop = np.linalg.eigvals(K_oop)
        print("eggs_K_oop =", eggs_K_oop)
        V_RB_op = np.zeros((24, 3))
        V_RB_op[0:24:3, 0] += 1.0             # Z-translation.
        V_RB_op[0:24:3, 1] =  XNT[:, 1]      # X-rotation.
        V_RB_op[1:24:3, 1] += 1.0             # X-rotation.
        V_RB_op[0:24:3, 2] = -XNT[:, 0]      # X-rotation.
        V_RB_op[2:24:3, 2] += 1.0             # X-rotation.
        RB_forces_oop = K_oop @ V_RB_op
        print("RB_forces_oop =", RB_forces_oop)
        input("Press Enter to continue...")
 
    # --- Final part of the proceedings. Insert the IP and OOP parts into big
    #     matrix.
    irange = []
    jrange = []
    krange = []
    kk = -1
 
    for inode in range(8):
        kk += 1;  irange.append(kk)   # x translation
        kk += 1;  irange.append(kk)   # y translation
        kk += 1;  jrange.append(kk)   # z translation
        kk += 1;  jrange.append(kk)   # alpha (about x)
        kk += 1;  jrange.append(kk)   # beta  (about y)
        kk += 1;  krange.append(kk)   # beta  (about y)
 
    # --- Install the stiffness and mass properties into the matrices. ---
    KT = np.zeros((48, 48))
    MT = np.zeros((48, 48))
 
    ix = np.ix_(irange, irange)
    jx = np.ix_(jrange, jrange)
 
    KT[ix] = K_ip;   KT[jx] = K_oop
    MT[ix] = M_ip;   MT[jx] = M_oop
 
    # --- This final part is experimental. Assign properties to the 6th rotation ??
    #
    return KT, MT
