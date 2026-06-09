import numpy as np
from calstrn6i import calstrn6i
from calstrn6o import calstrn6o
from caldisp6i import caldisp6i
from caldisp6o import caldisp6o

def elemat6_x(XNT, mprops, idiagno=0):
    # --- elemat6_x ---                                                 |
    # Computes the 36x36 mass and stiffness matrices                    |
    # for the triang. flat-plate element in the X-Y plane whose nodes   |
    # are in <XNT> (order.  ...    3                                    |
    #                              5   6                                |
    #                              1   4   2  )                         |
    # The nodal coordinates are in "(X,Y)" form.                        |
    # <mprops> is a set of material properties. (Density, E, nu, t)     |
    #                                                                   |
    # <KT> is the usual element (elastic) stiffness matrix.             |
    # <MT> is the usual element mass matrix.                            |
    #                                                                   |
    # The element is derived as an "isoparametric" one.                 |
    # The shape functions are :: [  ( eta+neta)*( eta+neta+1)/2;        |
    #                               (1+ eta)*eta/2             ;        |
    #                               (1+neta)*neta/2            ;        |
    #                              -(1-eta^2)*neta             ;        |
    #                              -eta*(1-neta^2)             ;        |
    #                               (1+eta)*(1+neta)           ];       |
    # ------------------------------------------------------------------|
    # The displacement coordinates are u,v,w,a,b,g.                     |
    # The strains are : [Ett; Err; Ezz; Erz; Ezt; Etr].                 |
    # ELEMAT6_x  uses  10 Gauss Points.                                 |
    # The coordinate vector for this element is set to                  |
    # {1u,1v,1w,1a,1b,1g, 2u,2v,2w,2a,2b,2g, ... }                      |
    # where {u,v,w} are translations in {x,y,z} directions resp. and    |
    # a,b,g are rotations about the  {x,y,z} directions resp.           |
    # No stiffness or mass is associated with rotns about normals.      |
    # ------------------------------------------------------------------|

    # --- GSSP contains eta,neta coordinates for Gauss-points
    # --- as well as the coefficients associated with those points.
    # --- for integration over the triangle [(-1,-1),(1,-1),(-1,1)].
    #     This uses a 7-point integration scheme. 
    w1a = 0.225000000000000     # 0.22500 00000 00000  (W)
    zet1a = 1/3;  zet2a = 1/3;  zet3a = 1/3
    w1b = 0.125939180544827     # 0.12593 91805 44827  (W)
    zet1b = 0.797426985353087   # 0.79742 69853 53087
    zet2b = 0.101286507323456   # 0.10128 65073 23456
    zet3b = 0.101286507323456   # 0.10128 65073 23456
    w1c = 0.132394152788506     # 0.13239 41527 88506  (W)
    zet1c = 0.470142064105115   # 0.47014 20641 05115
    zet2c = 0.470142064105115   # 0.47014 20641 05115
    zet3c = 0.059715871789770   # 0.05971 58717 89770
    GSSPT = np.array([
        [zet1a, zet2a, zet3a, w1a],
        [zet1b, zet2b, zet3b, w1b],
        [zet2b, zet3b, zet1b, w1b],
        [zet3b, zet1b, zet2b, w1b],
        [zet1c, zet2c, zet3c, w1c],
        [zet2c, zet3c, zet1c, w1c],
        [zet3c, zet1c, zet2c, w1c],
    ])

    VERTICES = np.array([
        [-1, -1],
        [ 1, -1],
        [-1,  1],
    ])

    GSSP = np.hstack([GSSPT[:, 0:3] @ VERTICES, (GSSPT[:, 3] * 2).reshape(-1, 1)])

    ngp = GSSP.shape[0]

    Rho = mprops[0]   # Density (kg/m3)
    E   = mprops[1]   # Young's modulus (N/m2).
    nu  = mprops[2]   # Poissons ratio
    th  = mprops[3]   # Element thickness (m)

    Edg = E / (1 - nu**2)
    Eod = Edg * nu
    G   = E / (2 * (1 + nu))

    YMmat = np.array([
        [Edg, Eod, 0],
        [Eod, Edg, 0],
        [0,   0,   G],
    ])   # This is for {Exx, Eyy, Exy}

    JMmat = np.array([
        [(Rho * th),            0,                      0             ],
        [0,          (Rho * th**3) / 12,                0             ],
        [0,                     0,          (Rho * th**3) / 12        ],
    ])   # This is for kinetic energy.

    # --- Initialise the in-plane and out-of-plane entries. ---
    K_ip  = np.zeros((12, 12));   K_oop = np.zeros((18, 18))
    M_ip  = np.zeros((12, 12));   M_oop = np.zeros((18, 18))

    for igp in range(ngp):                  # Step through the Gauss Points in turn

        eta  = GSSP[igp, 0];           neta = GSSP[igp, 1]

        tw = np.array([
             (eta + neta) * (eta + neta + 1) / 2,
             (1 + eta) * eta / 2,
             (1 + neta) * neta / 2,
            -(eta + neta) * (1 + eta),
            -(eta + neta) * (1 + neta),
             (1 + eta) * (1 + neta),
        ])

        tx = np.array([
             (eta + neta + 0.5),
             (0.5 + eta),
              0.0,
            -(1 + 2 * eta + neta),
            -(1 + neta),
             (1 + neta),
        ])

        ty = np.array([
             (eta + neta + 0.5),
              0.0,
             (0.5 + neta),
            -(1 + eta),
            -(1 + 2 * neta + eta),
             (1 + eta),
        ])

        Jaco = XNT.T @ np.column_stack([tx, ty])   # This is the Jacobian.
        DetJ = np.linalg.det(Jaco)                  # This is its determinant.
        Jaci = np.linalg.inv(Jaco)                  # Inverse of the Jacobian.

        factor = DetJ * GSSP[igp, 2]

        strns_i = calstrn6i(eta, neta, Jaci)    # Get a (12x3) matrix.
        strns_o = calstrn6o(eta, neta, Jaci)    # Get a (18x5) matrix.
        # Rows of <strns_i> and <strns_o> are element DoFs and Columns are "strains".
        # (see calstrn4i and calstrn4o for the definitions of these)
        disps_xy  = caldisp6i(eta, neta)        # In-plane displacements.
        disps_zab = caldisp6o(eta, neta)        # Out-of-plane displacements.

        # --- Now add the contributions to the system matrices. ---
        K_ip  = K_ip  + factor * (strns_i @ YMmat @ strns_i.T) * th
        K_oop = K_oop + factor * (strns_o[:, 0:3] @ YMmat @ strns_o[:, 0:3].T) * th**3 / 12
        K_oop = K_oop + factor * (strns_o[:, 3:5] * G @ strns_o[:, 3:5].T) * th
        M_ip  = M_ip  + factor * (Rho * th * disps_xy @ disps_xy.T)
        M_oop = M_oop + factor * (disps_zab @ JMmat @ disps_zab.T)

    # --- Make a check that rigid-body modes are OK.
    if idiagno == 2:
        print(' Diagnostic from within <ELEMAT6_x> ')
        eggs_K_ip = np.sort(np.linalg.eigvalsh(K_ip))
        eggs_K_ip = eggs_K_ip[0:6];  print(f"eggs_K_ip = {eggs_K_ip}")
        V_RB_ip = np.zeros((12, 3))
        V_RB_ip[0:11:2, 0] = V_RB_ip[0:11:2, 0] + 1.0    # X-translation.
        V_RB_ip[1:12:2, 1] = V_RB_ip[1:12:2, 1] + 1.0    # Y-translation.
        V_RB_ip[0:11:2, 2] = -XNT[:, 1]                   # Z-rotation.
        V_RB_ip[1:12:2, 2] =  XNT[:, 0]                   # Z-rotation.
        RB_forces_ip = np.max(K_ip @ V_RB_ip, axis=0) / np.max(np.abs(K_ip) @ np.abs(V_RB_ip), axis=0)
        print(f"RB_forces_ip = {RB_forces_ip}")
        eggs_K_oop = np.sort(np.linalg.eigvalsh(K_oop))
        eggs_K_oop = eggs_K_oop[0:6];  print(f"eggs_K_oop = {eggs_K_oop}")
        V_RB_op = np.zeros((18, 3))
        V_RB_op[0:16:3, 0] = V_RB_op[0:16:3, 0] + 1.0    # Z-translation.
        V_RB_op[0:16:3, 1] =  XNT[:, 1]                   # X-rotation.
        V_RB_op[1:17:3, 1] = V_RB_op[1:17:3, 1] + 1.0    # X-rotation.
        V_RB_op[0:16:3, 2] = -XNT[:, 0]                   # X-rotation.
        V_RB_op[2:18:3, 2] = V_RB_op[2:18:3, 2] + 1.0    # X-rotation.
        RB_forces_op = np.max(K_oop @ V_RB_op, axis=0) / np.max(np.abs(K_oop) @ np.abs(V_RB_op), axis=0)
        print(f"RB_forces_op = {RB_forces_op}")
        input("Press Enter to continue...")

    # --- Final part of the proceedings. Insert the IP and OOP parts into big
    #     matrix. 
    irange = np.zeros(12, dtype=int);  jrange = np.zeros(18, dtype=int);  krange = np.zeros(6, dtype=int)
    it = 0;   jt = 0;   kt = 0;   kk = 0
    for inode in range(6):
        irange[it] = kk;  it += 1;  kk += 1    # x translation
        irange[it] = kk;  it += 1;  kk += 1    # y translation
        jrange[jt] = kk;  jt += 1;  kk += 1    # z translation
        jrange[jt] = kk;  jt += 1;  kk += 1    # alpha (about x)
        jrange[jt] = kk;  jt += 1;  kk += 1    # beta  (about y)
        krange[kt] = kk;  kt += 1;  kk += 1    # beta  (about y)

    KT = np.zeros((36, 36))
    KT[np.ix_(irange, irange)] = K_ip
    KT[np.ix_(jrange, jrange)] = K_oop
    # ktsxth = mean(diag(KT(krange-2,krange-2))) + mean(diag(KT(krange-1,krange-1)));
    # ktsxth = ktsxth * 1.0E-3;        % Give a trivial rotational stiffness.
    # ktsxth = 0.0;
    # KT(krange,krange)=eye(6,6)*ktsxth;

    MT = np.zeros((36, 36))
    MT[np.ix_(irange, irange)] = M_ip
    MT[np.ix_(jrange, jrange)] = M_oop
    # mtsxth = mean(diag(MT(krange-2,krange-2))) + mean(diag(MT(krange-1,krange-1)));
    # mtsxth = mtsxth * 1.0E-13;       % Give a very notional mass for OOP rotns?
    # mtsxth = 0.0;                    % Set back to zero! 
    # MT(krange,krange)=eye(6,6)*mtsxth;

    return KT, MT