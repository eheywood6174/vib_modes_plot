import numpy as np
from scipy.linalg import svd
from elemat3_x import elemat3_x

def elemat3(XYZ, mprops, idiagno=0):
    """
    Flat-plate 3-noded triangular element with isotropic properties
    and constant thickness. Element matrices derived in XY plane then
    rotated back into the general plane of origin.
    XYZ is a 3x3 array containing {x,y,z} coordinates of each point.
    """
    if idiagno > 0:
        print(' ELEMAT3 ... diagnostic mode ')

    # --- Task 1. Find the common plane for the 3 nodes. ---
    A = np.hstack([np.ones((3,1)), XYZ])
    _, _, Vt = svd(A)
    V = Vt.T                   
    V4 = V[:, 3]                    
    a = V4[1:4]                     
    a = a / np.sqrt(a @ a)

    if a[2] > 0: # Avoid cancellation of digits
        b = np.array([0., 0., -1.])
    else:
        b = np.array([0., 0.,  1.])

    v = a - b
    v = v / np.sqrt(v @ v)
    HH = np.eye(3) - 2.0 * np.outer(v, v)
    HH[:, 2] = -HH[:, 2]          
    XYZ_x = XYZ @ HH

    # HARDCODED
    # Suppress near-zeros, in line with MatLab
    HH[np.abs(HH) < 1e-14] = 0.0

    # --- Now XYZ_x is almost completely "in the plane". ---
    XNT = XYZ_x[:, 0:2]            # Cut out Z information
    XYZn = np.hstack([XNT, np.zeros((3,1))]) @ HH.T #Note coords for flattened elem.

    KT, MT, _, _, _, _ = elemat3_x(XNT, mprops, idiagno)

    if np.mean(np.sign(np.diag(MT))) < 0:   # Account for neg. det.
        KT = -KT
        MT = -MT

    tol = 1.0E-12
    eKT = np.linalg.eigvalsh(KT)
    if np.min(eKT) < -tol * np.max(np.abs(eKT)):
        print(' ERROR : Trapped a non-PD stiffness within ELEMAT3 ')
        print(eKT)
        input('Press Enter to continue...')

    eMT = np.linalg.eigvalsh(MT)
    if np.min(eMT) < -tol * np.max(np.abs(eMT)):
        print(' ERROR : Trapped a non-PD mass within ELEMAT3 ')
        print(eMT)
        input('Press Enter to continue...')

    # --- Build block-diagonal rotation matrix ---
    HHmeg = np.zeros((18, 18))
    irange = np.array([0, 1, 2])    # 0-based
    HHmeg[np.ix_(irange, irange)] = HH.T
    for it in range(2*3 - 1):
        irange = irange + 3
        HHmeg[np.ix_(irange, irange)] = HH.T

    KE = HHmeg.T @ KT @ HHmeg
    ME = HHmeg.T @ MT @ HHmeg

    return KE, ME, XYZn