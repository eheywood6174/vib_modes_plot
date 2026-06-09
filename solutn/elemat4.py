import numpy as np
import matplotlib.pyplot as plt

from elemat4_x import elemat4_x
 
def elemat4(XYZ, mprops, idiagno=0):
    """
    This represents a flat-plate 4-noded quadrilateral element with
    isotropic properties and a constant thickness.
    The element matrices are derived in the XY place and then rotated back
    into the general plane of origin. The rotation os a Householder reflection
    with third column negated to make it a (det=1) object.
    XYZ is a a 8x3 array containing {x,y,z} coordinates of each point.
    """
    #XYZ = np.asarray(XYZ, dtype=float)
 
    if idiagno > 0:
        print(" ELEMAT4 ... diagnostic mode ")
 
    # ------------------------------------------------------------------
    # Task 1. Find the "common plane" via SVD of the augmented matrix.
    # ------------------------------------------------------------------
    A = np.hstack([np.ones((4, 1)), XYZ])
    _, _, Vt = np.linalg.svd(A)
    V = Vt.T 
    V4 = V[:, 3] 
    a = V4[1:4]
    a = a / np.sqrt(a @ a)

    if a[2]>0:
        b = np.array([0.0, 0.0, -1.0])
    else:
        b = np.array([0.0, 0.0, 1.0])
 
    v = a - b
    v = v / np.sqrt(v @ v)
    HH = np.eye(3) - 2.0 * np.outer(v, v)
    HH[:, 2] = -HH[:, 2]
    
    # HARDCODED
    # Suppress near-zeros, in line with MatLab
    HH[np.abs(HH) < 1e-14] = 0.0

    XYZ_x = XYZ @ HH

    #Now, XYZ_new is almost completely "in the plane".
    #HH.T @ old_position_coordinate = new_position_coordinate
    #HH.T @ old_deflection_coordinate = new_deflection_coordinate
 
    XNT = XYZ_x[:, :2] #Cut out the Z information
    XYZn = np.hstack([XNT, np.zeros((4, 1))]) @ HH.T #Node coords for flattened elem.
 
    if idiagno == 4:
        fig, ax = plt.subplots()
        ax.plot(XNT[:, 0], XNT[:, 1], 'ro')
        ax.plot(XNT[0, 0], XNT[0, 1], 'go')
        ax.plot(XNT[1, 0], XNT[1, 1], 'bo')
        ax.plot(XNT[2, 0], XNT[2, 1], 'yo')
        order = [0, 1, 3, 2, 0]
        ax.plot(XNT[order, 0], XNT[order, 1], 'b-')
        ax.set_aspect('equal')
        plt.show()
 
        print("det_HH =", np.linalg.det(HH))
        print("kudos  =", HH.T @ HH - np.eye(3))
        input("Press Enter to continue...")
 

    KT, MT = elemat4_x(XNT, mprops, idiagno) #Derive matrices in the plane
 
    # Account for neg. det.
    signs = np.sign(np.diag(MT))
    if np.mean(signs) < 0:
        KT = -KT
        MT = -MT
 
    #Check again for RGB modes
    if idiagno > 2:
        V_RGB1 = np.zeros((48, 6))
        V_RGB1[0:43:6, 0] += 1.0          # X-translation
        V_RGB1[1:44:6, 1] += 1.0          # Y-translation
        V_RGB1[2:45:6, 2] += 1.0          # Z-translation
 
        V_RGB1[2:45:6, 3] = XNT[:, 1]     # X-rotation (z-trans)
        V_RGB1[3:46:6, 3] += 1.0          # X-rotation
 
        V_RGB1[2:45:6, 4] = -XNT[:, 0]   # Y-rotation (z-trans)
        V_RGB1[4:47:6, 4] += 1.0          # Y-rotation
 
        V_RGB1[0:43:6, 5] = -XNT[:, 1]   # Z-rotation (x-trans)
        V_RGB1[1:44:6, 5] = XNT[:, 0]    # Z-rotation (y-trans)
        V_RGB1[5:48:6, 5] += 1.0          # Z-rotation
 
        RB_forces = KT @ V_RGB1
        print("max_RB_forces =", np.max(np.abs(RB_forces), axis=0))
        input("Press Enter to continue...")
 

    tol = 1.0e-12
    eKT = np.linalg.eigvalsh(KT)
    if eKT.min() < -tol * np.abs(eKT).max():
        print(" ERROR : Trapped a non-PD stiffness within ELEMAT8 ")
        print(eKT)
        input("Press Enter to continue...")
 
    eMT = np.linalg.eigvalsh(MT)
    if eMT.min() < -tol * np.abs(eMT).max():
        print(" ERROR : Trapped a non-PD mass within ELEMAT8 ")
        input("Press Enter to continue...")
 

    HHmeg = np.zeros((24, 24)) #A big block-diagonal rotn matrix
    irange = np.array([0, 1, 2])
    HHmeg[np.ix_(irange, irange)] = HH.T
    for _ in range(2 * 4 - 1):
        irange = irange + 3
        HHmeg[np.ix_(irange, irange)] = HH.T
 

    KE = HHmeg.T @ KT @ HHmeg
    ME = HHmeg.T @ MT @ HHmeg
 
    if idiagno == 3:
        eKE = np.sort(np.linalg.eigvalsh(KE))
        print("eKE =", eKE)
        input("Press Enter to continue...")
 
    if idiagno == 3: #Check again for RGB modes
        print("diag(HHmeg) =", np.diag(HHmeg))
        print(" Above is diagonal of HHmeg ")
        input("Press Enter to continue...")
 
        V_RGB2 = np.zeros((48, 6))
        V_RGB2[0:43:6, 0] += 1.0 #X-translation
        V_RGB2[1:44:6, 1] += 1.0 #Y-translation
        V_RGB2[2:45:6, 2] += 1.0 #Z-translation
 
        V_RGB2[1:44:6, 3] = -XYZ[:, 2] #X-rotation (y-trans)
        V_RGB2[2:45:6, 3] = XYZ[:, 1] #X-rotation (z-trans)
        V_RGB2[3:46:6, 3] += 1.0 #x-rotation
 
        V_RGB2[0:43:6, 4] = XYZ[:, 2] #Y-rotation (x-trans)
        V_RGB2[2:45:6, 4] = -XYZ[:, 0] #Y-rotation (z-trans)
        V_RGB2[4:47:6, 4] += 1.0 #Y-rotation
 
        V_RGB2[0:43:6, 5] = -XYZ[:, 1] #Z-rotation (x-trans)
        V_RGB2[1:44:6, 5] = XYZ[:, 0] #Z-rotation (y-trans)
        V_RGB2[5:48:6, 5] += 1.0 #Z-rotation
 
        RB_forces = KE @ V_RGB2
        print("max_RB_forces =", np.max(np.abs(RB_forces), axis=0))
        print(" These are the (Rigid-Body) forces required ")
        input("Press Enter to continue...")
 
    return KE, ME, XYZn
