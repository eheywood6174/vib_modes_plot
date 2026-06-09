import numpy as np
from elemat8_x import elemat8_x

def elemat8(XYZ, mprops, idiagno=0):
    # --- elemat8 ---
    # This represents a flat-plate 8-noded quadrilateral element with 
    # isotropic properties and a constant thickness.
    # The element matrices are derived in the XY plane and then rotated back.
    # into the general plane of origin. The rotation is a Householder reflection
    # with third column negated to make it a (det=1) object. 
    # XYZ is a (8 x 3) array containing {x,y,z} coordinates of each point. 
    # ------------------------------------------------------------------------

    if idiagno > 0:
        print(' ELEMAT8 ... diagnostic mode ')

    # --- Task 1. Find the "common plane". ---
    A = np.hstack([np.ones((8, 1)), XYZ])
    U, Sig, Vt = np.linalg.svd(A)
    V = Vt.T
    V4 = V[:, 3];    a = V4[1:4];      a = a / np.sqrt(a @ a)
    if a[2] > 0:     b = np.array([0, 0, -1.0])
    else:            b = np.array([0, 0,  1.0])
    v = a - b;  v = v / np.sqrt(v @ v);    HH = np.eye(3) - 2.0 * np.outer(v, v)
    HH[:, 2] = -HH[:, 2];                 XYZ_x = XYZ @ HH
    # --- --- Now, XYZ_new is almost completely "in the plane". ---
    # HH'*old_position_coordinate   = new_position_coordinate. 
    # HH'*old_deflection_coordinate = new_deflection_coordinate.

    XNT = XYZ_x[:, 0:2]                        # Cut out the Z information.
    XYZn = np.hstack([XNT, np.zeros((8, 1))]) @ HH.T  # Node coords for flattened elem.

    if idiagno == 4:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, num=1)
        ax.plot(XNT[:, 0], XNT[:, 1], 'ro')
        ax.plot(XNT[0, 0], XNT[0, 1], 'go')
        ax.plot(XNT[1, 0], XNT[1, 1], 'bo')
        ax.plot(XNT[2, 0], XNT[2, 1], 'yo')
        ax.set_aspect('equal')
        ordr = [0, 4, 1, 6, 3, 7, 2, 5, 0]
        ax.plot(XNT[ordr, 0], XNT[ordr, 1], 'b-')
        plt.show()
        input("Press Enter to continue...")
        det_HH = np.linalg.det(HH);  print(f"det_HH = {det_HH}")
        kudos = HH.T @ HH - np.eye(3);  print(f"kudos = {kudos}")
        input("Press Enter to continue...")

    KT, MT = elemat8_x(XNT, mprops, idiagno)   # Derive matrices in the plane.
    if np.mean(np.sign(np.diag(MT))) < 0:       # Account for neg. det.
        KT = -KT;    MT = -MT

    if idiagno > 2:                              # Check again for RGB modes.
        V_RGB1 = np.zeros((48, 6))
        V_RGB1[0:43:6, 0] = V_RGB1[0:43:6, 0] + 1.0    # X-translation.
        V_RGB1[1:44:6, 1] = V_RGB1[1:44:6, 1] + 1.0    # Y-translation.
        V_RGB1[2:45:6, 2] = V_RGB1[2:45:6, 2] + 1.0    # Z-translation.

        V_RGB1[2:45:6, 3] =  XNT[:, 1]                 # X-rotation. (z-trans)
        V_RGB1[3:46:6, 3] = V_RGB1[3:46:6, 3] + 1.0    # X-rotation.

        V_RGB1[2:45:6, 4] = -XNT[:, 0]                 # Y-rotation. (z-trans)
        V_RGB1[4:47:6, 4] = V_RGB1[4:47:6, 4] + 1.0    # Y-rotation.

        V_RGB1[0:43:6, 5] = -XNT[:, 1]                 # Z-rotation. (x-trans)
        V_RGB1[1:44:6, 5] =  XNT[:, 0]                 # Z-rotation. (y-trans)
        V_RGB1[5:48:6, 5] = V_RGB1[5:48:6, 5] + 1.0    # Z-rotation.

        RB_forces = KT @ V_RGB1
        max_RB_forces = np.max(np.abs(RB_forces), axis=0);  print(f"max_RB_forces = {max_RB_forces}")
        input("Press Enter to continue...")

    tol = 1.0E-12
    eKT = np.linalg.eigvalsh(KT)
    if np.min(eKT) < -tol * np.max(np.abs(eKT)):
        print(' ERROR : Trapped a non-PD stiffness within ELEMAT8 ')
        print(eKT)
        input("Press Enter to continue...")
    eMT = np.linalg.eigvalsh(MT)
    if np.min(eMT) < -tol * np.max(np.abs(eMT)):
        print(' ERROR : Trapped a non-PD mass within ELEMAT8 ')
        input("Press Enter to continue...")

    HHmeg = np.zeros((48, 48))                  # A big block-diagonal rotn matrix.
    irange = np.array([0, 1, 2]);  HHmeg[np.ix_(irange, irange)] = HH.T
    for it in range(1, 2 * 8):
        irange = irange + 3
        HHmeg[np.ix_(irange, irange)] = HH.T

    KE = HHmeg.T @ KT @ HHmeg
    ME = HHmeg.T @ MT @ HHmeg

    if idiagno == 3:
        eKE = np.sort(np.linalg.eigvalsh(KE));  print(f"eKE = {eKE}")
        input("Press Enter to continue...")

    if idiagno == 3:                             # Check again for RGB modes.
        dHHM = np.diag(HHmeg);  print(f"dHHM = {dHHM}")
        print(' Above is diagonal of HHmeg ');  input("Press Enter to continue...")

        V_RGB2 = np.zeros((48, 6))

        V_RGB2[0:43:6, 0] = V_RGB2[0:43:6, 0] + 1.0    # X-translation.
        V_RGB2[1:44:6, 1] = V_RGB2[1:44:6, 1] + 1.0    # Y-translation.
        V_RGB2[2:45:6, 2] = V_RGB2[2:45:6, 2] + 1.0    # Z-translation.

        V_RGB2[1:44:6, 3] = -XYZ[:, 2]                 # X-rotation. (y-trans)
        V_RGB2[2:45:6, 3] =  XYZ[:, 1]                 # X-rotation. (z-trans)
        V_RGB2[3:46:6, 3] = V_RGB2[3:46:6, 3] + 1.0    # X-rotation.

        V_RGB2[0:43:6, 4] =  XYZ[:, 2]                 # Y-rotation. (x-trans)
        V_RGB2[2:45:6, 4] = -XYZ[:, 0]                 # Y-rotation. (z-trans)
        V_RGB2[4:47:6, 4] = V_RGB2[4:47:6, 4] + 1.0    # Y-rotation.

        V_RGB2[0:43:6, 5] = -XYZ[:, 1]                 # Z-rotation. (x-trans)
        V_RGB2[1:44:6, 5] =  XYZ[:, 0]                 # Z-rotation. (y-trans)
        V_RGB2[5:48:6, 5] = V_RGB2[5:48:6, 5] + 1.0    # Z-rotation.

        RB_forces = KE @ V_RGB2
        max_RB_forces = np.max(np.abs(RB_forces), axis=0);  print(f"max_RB_forces = {max_RB_forces}")
        print(' These are the (Rigid-Body) forces required ')
        input("Press Enter to continue...")
        proj_onto_1 = V_RGB1 @ np.linalg.solve(V_RGB1.T @ V_RGB1, V_RGB1.T)
        V_RGB3a = HHmeg @ V_RGB2;    err3a = np.max(np.abs((np.eye(48) - proj_onto_1) @ V_RGB3a), axis=0);  print(f"err3a = {err3a}")
        V_RGB3b = HHmeg.T @ V_RGB2;  err3b = np.max(np.abs((np.eye(48) - proj_onto_1) @ V_RGB3b), axis=0);  print(f"err3b = {err3b}")

        proj_onto_2 = V_RGB2 @ np.linalg.solve(V_RGB2.T @ V_RGB2, V_RGB2.T)
        V_RGB4a = HHmeg @ V_RGB1;    err4a = np.max(np.abs((np.eye(48) - proj_onto_2) @ V_RGB4a), axis=0);  print(f"err4a = {err4a}")
        V_RGB4b = HHmeg.T @ V_RGB1;  err4b = np.max(np.abs((np.eye(48) - proj_onto_2) @ V_RGB4b), axis=0);  print(f"err4b = {err4b}")
        input("Press Enter to continue...")

        NODE_1_XS_orig = np.array([
            [0,            XYZ[0, 2],  -XYZ[0, 1]],
            [-XYZ[0, 2],  0,            XYZ[0, 0]],
            [XYZ[0, 1],  -XYZ[0, 0],   0         ]
        ])

        NODE_1_XS_modd = np.array([
            [0,            XYZ[0, 2],  -XYZ[0, 1]],
            [-XYZ[0, 2],  0,            XYZ[0, 0]],
            [XYZ[0, 1],  -XYZ[0, 0],   0         ]
        ])

    return KE, ME, XYZn