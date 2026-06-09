import numpy as np
import matplotlib.pyplot as plt

from elemat6_x import elemat6_x

def elemat6(XYZ,mprops,idiagno):
    """
    This represents a flat-plate 6-noded quadrilateral element with 
    isotropic properties and a constant thickness.
    The element matrices are derived in the XY plane and then rotated back.
    into the general plane of origin. The rotation is a Householder reflection
    with third column negated to make it a (det=1) object. 
    XYZ is a 6 x 3 array containing {x,y,z} coordinates of each point
                   in the original element definition.
    XYZn is a 6 x 3 array containing {x,y,z} coordinates of each point 
                   in the flattened element definition.
    """

    if idiagno>0:
        print(" ELEMAT6 ... diagnostic mode")
    
    #Task 1: Find the common plane
    A = np.hstack([np.ones([6,1]), XYZ])
    _, _, Vt = np.linalg.svd(A)
    V = Vt.T
    V4 = V[:,3]
    a = V4[1:4]
    a = a/np.sqrt(a @ a)

    if a[2]>0:
        b = np.array([0,0,-1])
    else:
        b = np.array([0,0,1])
    
    v = a-b
    v = v/np.sqrt(v @ v)
    HH = np.eye(3) - 2*np.outer(v,v)
    HH[:,2] = -HH[:,2]
    XYZ_x = XYZ @ HH

    #Now XYZ_new is almost completely "in the plane"
    #HH.T @ old_position_coordinate = new_position_coordinate
    #HH.T @ old_deflection_coordinate = new_deflection_coordinate

    XNT = XYZ_x[:,0:2] #Cut out the Z information
    XYZn = np.hstack([XNT, np.zeros([6,1])]) @ HH.T #Node coords for flattened elem.

    if idiagno>3:
        fig, ax = plt.subplots()
        ax.plot(XNT[:,0], XNT[:,1], 'ro')
        ax.plot(XNT[0,0], XNT[0,1], 'go')
        ax.plot(XNT[1,0], XNT[1,1], 'bo')
        ax.plot(XNT[2,0], XNT[2,1], 'yo')
        ordr = np.array([0, 1, 3, 2, 0])
        ax.plot(XNT[ordr,0], XNT[ordr,1], 'b-')
        ax.set_axis('equal')
        plt.show()

        print(f'det_HH = {np.linalg.det(HH)}')
        print(f'kudos = {HH.T @ HH - np.eye(3)}')
        input("Press Enter to continue...")
    
    [KT,MT] = elemat6_x(XNT, mprops, idiagno)

    signs = np.sign(MT)
    if np.mean(signs)<0:
        KT = -KT
        MT = -MT

    if idiagno>2: #Check first time for RGB modes
        V_RGB1 = np.zeros([36,6]) #X-translation
        V_RGB1[0:31:6,0] += 1 #X-translation
        V_RGB1[1:32:6,1] += 1 #Y-trnaslation
        V_RGB1[2:33:6,2] += 1 #Z-translation

        V_RGB1[2:33:3,3] = XNT[:,1] #X-rotation (Z-trans)
        V_RGB1[3:34:6,3] += 1 #X-rotation

        V_RGB1[2:33:6,4] = -XNT[:,0] #Y-rotation (Z-trans)
        V_RGB1[4:35:6,4] += 1 #Y-rotation

        V_RGB1[0:31:6,5] = -XNT[:,1] #Z-rotation (X-trans)
        V_RGB1[1:32:6,5] = XNT[:,0] #Z-rotation(Y-trans)
        V_RGB1[5:36:6,5] += 1 #Z-rotation

        RB_forcesA = KT @ V_RGB1
        RB_forcesB = np.abs(KT)*np.abs(V_RGB1)
        RGB_fractions = np.max(RB_forcesA)/np.max(RB_forcesB)
        print(f'RB_forcesA = {RB_forcesA}')
        print(f'RB_forcesB = {RB_forcesB}')
        print(f'RGB_fractions = {RGB_fractions}')
        input("Press Enter to continue...")
    
    tol = 1.0E-12
    eMT, UMT = np.linalg.eig(MT)
    if np.min(eMT)<tol*np.max(np.abs(eMT)):
        print('ERROR: Trapped a non-PD mass within ELEMAT6')
        DEMT = np.diag(eMT)
        DEMT = np.max([DEMT, DEMT*0.0])
        MT = UMT*np.diag(DEMT)*np.linalg.inv(DEMT)
        MT = (MT+np.linalg.matrix_transpose(MT)) / 2.0
    
    HHmeg = np.zeros([36,36]) #Big block-diagonal rotn. matrix
    irange = [0,1,2]
    HHmeg[irange,irange] = np.linalg.Matrix_transpose(HH)
    for it in range(10):
        irange += 3
        HHmeg[irange,irange] = np.linalg.matrix_transpose(HH)
    
    KE = np.linalg.matrix_transpose @ KT @ HHmeg
    ME = np.linalg.matrix_transpose @ MT @ HHmeg

    if idiagno==3:
        eKE = np.linalg.eigvalsh(KE)
        isort = np.argsort(eKE)
        eKE = eKE[isort]

    if idiagno==3:
        dHHM = np.diag(HHmeg)
        print(f'Diagonal of HHmeg: {dHHM}')
        input("Press Enter to continue...")

        V_RGB2 = np.zeros([48,6])

        V_RGB2[0:43:6, 0] = V_RGB2[0:43:6, 0] + 1.0 #X-rotation
        V_RGB2[1:44:6, 1] = V_RGB2[1:44:6, 1] + 1.0 #Y-rotation
        V_RGB2[2:45:6, 2] = V_RGB2[2:45:6, 2] + 1.0 #Z-rotation

        V_RGB2[1:44:6, 3] = -XYZ[:, 2] # X-rotation (y-trans)
        V_RGB2[2:45:6, 3] =  XYZ[:, 1] # X-rotation (z-trans)
        V_RGB2[3:46:6, 3] = V_RGB2[3:46:6, 3] + 1.0 # X-rotation

        V_RGB2[0:43:6, 4] =  XYZ[:, 2] # Y-rotation (x-trans)
        V_RGB2[2:45:6, 4] = -XYZ[:, 0] # Y-rotation (z-trans)
        V_RGB2[4:47:6, 4] = V_RGB2[4:47:6, 4] + 1.0 # Y-rotation

        V_RGB2[0:43:6, 5] = -XYZ[:, 1] # Z-rotation (x-trans)
        V_RGB2[1:44:6, 5] =  XYZ[:, 0] # Z-rotation (y-trans)
        V_RGB2[5:48:6, 5] = V_RGB2[5:48:6, 5] + 1.0 # Z-rotation

        RB_forces = KE @ V_RGB2
        max_RB_forces = np.max(np.abs(RB_forces), axis=0)
        print(max_RB_forces)
        print(' These are the (Rigid-Body) forces required ')
        input("Press Enter to continue...")

        proj_onto_1 = V_RGB1 @ np.linalg.solve(V_RGB1.T @ V_RGB1, V_RGB1.T)
        V_RGB3a = HHmeg @ V_RGB2
        err3a = np.max(np.abs((np.eye(48) - proj_onto_1) @ V_RGB3a), axis=0)
        print(f"err3a = {err3a}")

        V_RGB3b = HHmeg.T @ V_RGB2
        err3b = np.max(np.abs((np.eye(48) - proj_onto_1) @ V_RGB3b), axis=0)
        print(f"err3b = {err3b}")

        proj_onto_2 = V_RGB2 @ np.linalg.solve(V_RGB2.T @ V_RGB2, V_RGB2.T)
        V_RGB4a = HHmeg @ V_RGB1
        err4a = np.max(np.abs((np.eye(48) - proj_onto_2) @ V_RGB4a), axis=0)
        print(f"err4a = {err4a}")

        V_RGB4b = HHmeg.T @ V_RGB1
        err4b = np.max(np.abs((np.eye(48) - proj_onto_2) @ V_RGB4b), axis=0)
        print(f"err4b = {err4b}")
        input("Press Enter to continue...")

        NODE_1_XS_orig = np.array([
            [0,           XYZ[0, 2],  -XYZ[0, 1]],
            [-XYZ[0, 2],  0,           XYZ[0, 0]],
            [XYZ[0, 1],  -XYZ[0, 0],  0         ]
        ])

        NODE_1_XS_modd = np.array([
            [0,           XYZ[0, 2],  -XYZ[0, 1]],
            [-XYZ[0, 2],  0,           XYZ[0, 0]],
            [XYZ[0, 1],  -XYZ[0, 0],  0         ]
        ])
    
    return KE, ME, XYZn