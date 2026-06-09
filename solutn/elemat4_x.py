import numpy as np
 
from calstrn4i import calstrn4i
from calstrn4o import calstrn4o
from caldisp4i import caldisp4i
from caldisp4o import caldisp4o

def elemat4_x(XNT, mprops, idiagno=0):
    """
    --- elemat4_x ---                                                 |
    Computes the 24x24 mass and stiffness matrices                    |
    for the quad. flat-plate element in the X-Y plane whose nodes     |
    are in <XNT> (zig-zag order.  ...    3   4                        |
                                         1   2  )                     |
    The nodal coordinates are in "(X,Y)" form.                        |
    <mprops> is a set of material properties. (Density, E, nu, t)     |
                                                                      |
    <KT> is the usual element (elastic) stiffness matrix.             |
    <MT> is the usual element mass matrix.                            |
                                                                      |
    The element is derived as an "isoparametric" one.                 |
    The shape functions are :: (1 - eta) * (1 - neta) /4.0            |
                               (1 + eta) * (1 - neta) /4.0            |
                               (1 - eta) * (1 + neta) /4.0            |
                               (1 + eta) * (1 + neta) /4.0            |
    The displacement coordinates are u,v,w,a,b,g.                     |
    ------------------------------------------------------------------|
    The strains are : [Ett; Err; Ezz; Erz; Ezt; Etr].                 |
    ELEMAT4_x  uses  4 Gauss Points.                                  |
    The coordinate vector for this element is set to                  |
    {1u,1v,1w,1a,1b,1g, 2u,2v,2w,2a,2b,2g, ... }                      |
    where {u,v,w} are translations in {x,y,z} directions resp. and    |
    a,b,g are rotations about the  {x,y,z} directions resp.           |
    No stiffness or mass is associated with rotns about normals.      |
    ------------------------------------------------------------------|
    """
    XNT = np.asarray(XNT, dtype=float)
 
    # --- GSSP contains eta, neta coordinates for gauss-points
    # --- as well as the coefficients associated with those points.
    # --- for integration over the square [(-1,-1),(1,-1),(-1,1),(1,1)].
    GSSP = np.array([
        [-0.577350269189626, -0.577350269189626, 1.0],
        [ 0.577350269189626, -0.577350269189626, 1.0],
        [-0.577350269189626,  0.577350269189626, 1.0],
        [ 0.577350269189626,  0.577350269189626, 1.0],
    ])
 
    ngp = GSSP.shape[0]
 
    Rho = mprops[0]   # Density (kg/m3)
    E   = mprops[1]   # Young's modulus (N/m2).
    nu  = mprops[2]   # Poissons ratio
    th  = mprops[3]   # Element thickness (m)
 
    Edg = E / (1 - nu**2)
    Eod = Edg * nu
    G   = E / (2 * (1 + nu))
 
    YMmat = np.array([
        [Edg, Eod, 0.0],
        [Eod, Edg, 0.0],
        [0.0, 0.0,   G],
    ])  # This is for {Exx, Eyy, Exy}
 
    JMmat = np.array([
        [Rho * th,               0.0,                    0.0],
        [     0.0, (Rho * th**3) / 12,                   0.0],
        [     0.0,               0.0,  (Rho * th**3) / 12   ],
    ])  # This is for kinetic energy. 
 
    # --- Initialise the in-plane and out-of-plane entries. ---
    K_ip  = np.zeros((8,  8))
    K_oop = np.zeros((12, 12))
    M_ip  = np.zeros((8,  8))
    M_oop = np.zeros((12, 12))
 
    for igp in range(ngp):          # Step through the Gauss Points in turn
 
        eta  = GSSP[igp, 0]
        neta = GSSP[igp, 1]
 
        tw = np.array([
            (1 - eta) * (1 - neta) / 4.0,
            (1 + eta) * (1 - neta) / 4.0,
            (1 - eta) * (1 + neta) / 4.0,
            (1 + eta) * (1 + neta) / 4.0,
        ])
 
        tx = np.array([
            -(1.0 - neta),
             (1.0 - neta),
            -(1.0 + neta),
             (1.0 + neta),
        ]) / 4.0   # Derivatives of shape fn.s w.r.t. <eta>
 
        ty = np.array([
            -(1.0 - eta),
            -(1.0 + eta),
             (1.0 - eta),
             (1.0 + eta),
        ]) / 4.0   # Derivatives of shape fn.s w.r.t. <neta>
 
        Jaco = XNT.T @ np.column_stack([tx, ty])   # This is the Jacobian.
        DetJ = np.linalg.det(Jaco)                  # This is its determinant.
        Jaci = np.linalg.inv(Jaco)                  # Inverse of the Jacobian.
 
        factor = DetJ * GSSP[igp, 2]
 
        strns_i   = calstrn4i(eta, neta, Jaci)    # Get a ( 8x3) matrix.
        strns_o   = calstrn4o(eta, neta, Jaci)    # Get a (12x5) matrix.
        # Rows of <strns_i> and <strns_o> are element DoFs and Columns are "strains".
        # (see calstrn4i and calstrn4o for the definitions of these)
        disps_xy  = caldisp4i(eta, neta)           # In-plane displacements.
        disps_zab = caldisp4o(eta, neta)           # Out-of-plane displacements.
 
        # --- Now add the contributions to the system matrices. ---
        K_ip  = K_ip  + factor * (strns_i @ YMmat @ strns_i.T) * th
        K_oop = K_oop + factor * (strns_o[:, 0:3] @ YMmat @ strns_o[:, 0:3].T) * th * th / 12
        K_oop = K_oop + factor * (strns_o[:, 3:5] * G @ strns_o[:, 3:5].T) * th
        M_ip  = M_ip  + factor * (Rho * th * (disps_xy @ disps_xy.T))
        M_oop = M_oop + factor * (disps_zab @ JMmat @ disps_zab.T)
 
    if idiagno == 1:
        print(f" GP # {igp + 1} .. here is LT ")
        input("Press Enter to continue...")
 
    irange = np.zeros(8,  dtype=int)
    jrange = np.zeros(12, dtype=int)
    ik = 0;  jk = 0;  kk = 0
    for inode in range(4):
        irange[ik] = kk;  ik += 1;  kk += 1
        irange[ik] = kk;  ik += 1;  kk += 1
        jrange[jk] = kk;  jk += 1;  kk += 1
        jrange[jk] = kk;  jk += 1;  kk += 1
        jrange[jk] = kk;  jk += 1;  kk += 1
        kk += 1                                 # Skip rotation about out-of-plane axis.
 
    KT = np.zeros((24, 24))
    KT[np.ix_(irange, irange)] = K_ip
    KT[np.ix_(jrange, jrange)] = K_oop
 
    MT = np.zeros((24, 24))
    MT[np.ix_(irange, irange)] = M_ip
    MT[np.ix_(jrange, jrange)] = M_oop
 
    return KT, MT
