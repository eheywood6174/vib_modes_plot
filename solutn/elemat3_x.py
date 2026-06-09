import numpy as np

from calstrn3i import calstrn3i
from calstrn3o import calstrn3o
from caldisp3i import caldisp3i
from caldisp3o import caldisp3o

def elemat3_x(XNT, mprops, idiagno=0):
    """
    Computes the 18x18 mass and stiffness matrices for the triangular
    flat-plate element in the X-Y plane whose nodes are in XNT.
    Node sequence: 1, 2, 3 (anti-clockwise for positive orientation).
    Reference frame nodes: (-1,-1), (1,-1), (-1,1).
    mprops: (Density, E, nu, t)
    """
    GSSP = np.array([[-1/3, -1/3, 2.0]])   # Note: total area is 2.0
    ngp = GSSP.shape[0]

    Rho = mprops[0]   # Density (kg/m3)
    E   = mprops[1]   # Young's modulus (N/m2)
    nu  = mprops[2]   # Poisson's ratio
    th  = mprops[3]   # Element thickness (m)

    # --- In-plane constitutive relations ---
    Edg = E / (1 - nu**2)
    Eod = Edg * nu
    G   = E / (2 * (1 + nu))

    YMmat = np.array([
        [Edg, Eod,  0],
        [Eod, Edg,  0],
        [0,    0,   G]
    ])

    JMmat = np.array([
        [Rho*th,            0,                  0          ],
        [0,      (Rho*th**3)/12,                0          ],
        [0,                 0,       (Rho*th**3)/12        ]
    ])

    # --- Initialise in-plane and out-of-plane matrices ---
    K_ip  = np.zeros((6, 6));   K_oop = np.zeros((9, 9))
    M_ip  = np.zeros((6, 6));   M_oop = np.zeros((9, 9))

    for igp in range(ngp):
        eta  = GSSP[igp, 0]
        zeta = GSSP[igp, 1]

        tw = np.array([-(eta + zeta),
                        (1 + eta),
                        (1 + zeta)]) / 2      # Zeroth-order shape functions

        tx = np.array([-1.0,
                        1.0,
                        0.0]) / 2             # Derivatives w.r.t. eta

        ty = np.array([-1.0,
                        0.0,
                        1.0]) / 2             # Derivatives w.r.t. zeta

        Jaco = XNT.T @ np.column_stack([tx, ty])
        DetJ = np.linalg.det(Jaco)
        Jaci = np.linalg.inv(Jaco) 
        factor = DetJ * GSSP[igp, 2]

        strns_i = calstrn3i(eta, zeta, Jaci)    # (6x3) matrix
        strns_o = calstrn3o(eta, zeta, Jaci)    # (9x5) matrix
        disps_xy  = caldisp3i(eta, zeta)        # In-plane displacements
        disps_zab = caldisp3o(eta, zeta)        # Out-of-plane displacements

        K_ip  += factor * (strns_i @ YMmat @ strns_i.T) * th
        K_oop += factor * (strns_o[:, 0:3] @ YMmat @ strns_o[:, 0:3].T) * th**2 / 12
        K_oop += factor * (strns_o[:, 3:5] @ (G * strns_o[:, 3:5].T)) * th
        M_ip  += factor * (Rho * th * disps_xy @ disps_xy.T)
        M_oop += factor * (disps_zab @ JMmat @ disps_zab.T)
        
    if idiagno == 1:
        print(f' <elemat3_x>: GP #{igp+1} .. done')

    # --- Determine where to insert ip and oop components ---
    irange = np.zeros(6, dtype=int)
    jrange = np.zeros(9, dtype=int)
    ik = 0;  jk = 0;  kk = -1    # 0-based, so start kk at -1

    for inode in range(3):
        kk += 1;  irange[ik] = kk;  ik += 1
        kk += 1;  irange[ik] = kk;  ik += 1
        kk += 1;  jrange[jk] = kk;  jk += 1
        kk += 1;  jrange[jk] = kk;  jk += 1
        kk += 1;  jrange[jk] = kk;  jk += 1
        kk += 1                      # Skip rotation about out-of-plane axis

    # --- Insert matrices ---
    KT = np.zeros((18, 18))
    MT = np.zeros((18, 18))
    KT[np.ix_(irange, irange)] = K_ip
    KT[np.ix_(jrange, jrange)] = K_oop
    MT[np.ix_(irange, irange)] = M_ip
    MT[np.ix_(jrange, jrange)] = M_oop

    return KT, MT, K_ip, M_ip, K_oop, M_oop