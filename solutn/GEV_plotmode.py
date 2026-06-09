import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
 
from findlabl import findlabl
 
 
def GEV_plotmode(NODESET, ELESET, BOUND, alf_x, alf_y, alf_z, Vvec, imode, NF):
    # --- GEV_plotmode ---
    # This function plots an image of the deformed/deflected shape.
    # ------------------------------------------------------------------------
 
    # --- Establish the array sizes.
    NNOD = NODESET.shape[0]      # This is the number of nodes in the model.
    NELE = ELESET.shape[0]       # This is the number of elements in the model.
    NBND = BOUND.shape[0]        # This is the number of links in the boundary.
 
    # --- Extract the translations from Vvec. ---
    Nod_Trnslns = np.zeros((NNOD, 3))
    krng = np.array([0, 1, 2])   # 0-based: DoFs 0,1,2 are x,y,z translations
    for inod in range(NNOD):
        Nod_Trnslns[inod, :] = Vvec[krng]
        krng += 6
 
    Nod_Mags   = np.sqrt(Nod_Trnslns**2 @ np.array([1, 1, 1]))
    mx_Nod_Mag = np.max(Nod_Mags)
    # dfmx = float(input(' Enter desired max nodal deflection in structural units : '))
    dfmx = 0.35 - 0.005 * imode
    #dfmx = 0.0
    scal = dfmx / mx_Nod_Mag     # Determine the scaling ratio.
    Nod_Trnslns_S = Nod_Trnslns * scal
    NODSET0 = NODESET.copy()                                            # Undeflected.
    NODSET1 = np.column_stack([NODESET[:, 0],
                                NODESET[:, 1:4] + Nod_Trnslns_S])      # Deflected.

    # Generate the rotation matrix BigRot.
    # --- Transform the nodes by rotating about Y-axis
    Rot3x3x = np.array([[1,          0,           0         ],
                         [0,  np.cos(alf_x),  np.sin(alf_x) ],
                         [0, -np.sin(alf_x),  np.cos(alf_x) ]])
    Rot3x3y = np.array([[ np.cos(alf_y),  0, -np.sin(alf_y)],
                         [0,              1,  0             ],
                         [ np.sin(alf_y),  0,  np.cos(alf_y)]])
    Rot3x3z = np.array([[ np.cos(alf_z),  np.sin(alf_z),  0],
                         [-np.sin(alf_z),  np.cos(alf_z),  0],
                         [0,              0,               1]])
    Rot3x3 = Rot3x3x @ Rot3x3y @ Rot3x3z
    BigRot = np.block([[np.array([[1]]),  np.zeros((1, 3))],
                       [np.zeros((3, 1)), Rot3x3          ]])
    NODSET2 = NODSET0 @ BigRot      # Undeflected, rotated.
    NODSET3 = NODSET1 @ BigRot      # Deflected, rotated.
 
    fig = plt.figure(1)
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_aspect('equal')
 
    # --- First plot the boundary lines (undeflected). ---
    for ibnd in range(NBND):
        n_labels  = BOUND[ibnd, 0:2].astype(int)
        n_indices = findlabl(NODSET2, n_labels)
        irang     = [n_indices[0], n_indices[1]]
        ax.plot3D(NODSET2[irang, 1], NODSET2[irang, 2], NODSET2[irang, 3],
                  'k', linewidth=3)
 
    # --- Now plot the faceted view. ---
    for iele in range(NELE):
        e_type = int(ELESET[iele, 0])
 
        if e_type == 8:    # This is an 8-node quad element.
            n_labels  = ELESET[iele, 2:10].astype(int)
            n_indices = findlabl(NODSET3, n_labels)
            TNODS     = NODSET3[n_indices, 1:4]   # columns x,y,z (0-based cols 1,2,3)
            # Centroid: corners weighted 1, midside nodes weighted 4
            tx = (np.sum(TNODS[[0, 1, 2, 3], 0]) + np.sum(TNODS[[4, 5, 6, 7], 0]) * 4) / 20
            ty = (np.sum(TNODS[[0, 1, 2, 3], 1]) + np.sum(TNODS[[4, 5, 6, 7], 1]) * 4) / 20
            tz = (np.sum(TNODS[[0, 1, 2, 3], 2]) + np.sum(TNODS[[4, 5, 6, 7], 2]) * 4) / 20
            # Sub-patch 1: node1 - midside5 - centre - midside6 - node1
            verts1 = [[TNODS[0], TNODS[4], [tx, ty, tz], TNODS[5]]]
            ax.add_collection3d(Poly3DCollection(verts1, alpha=0.5,
                                                  facecolor='cyan', edgecolor='grey'))
            # Sub-patch 2: midside5 - node2 - midside7 - centre - midside5
            verts2 = [[TNODS[4], TNODS[1], TNODS[6], [tx, ty, tz]]]
            ax.add_collection3d(Poly3DCollection(verts2, alpha=0.5,
                                                  facecolor='cyan', edgecolor='grey'))
 
        elif e_type == 6:
            n_labels  = ELESET[iele, 2:10].astype(int)
            n_indices = findlabl(NODSET3, n_labels)
            TNODS     = NODSET3[n_indices, 1:4]
 
        elif e_type == 4:
            n_labels  = ELESET[iele, 2:6].astype(int)
            n_indices = findlabl(NODSET3, n_labels)
            TNODS     = NODSET3[n_indices, 1:4]
            verts = [[TNODS[0], TNODS[1], TNODS[3], TNODS[2]]]
            ax.add_collection3d(Poly3DCollection(verts, alpha=0.5,
                                                  facecolor='cyan', edgecolor='grey'))
 
        elif e_type == 3:
            n_labels  = ELESET[iele, 2:5].astype(int)
            n_indices = findlabl(NODSET3, n_labels)
            TNODS     = NODSET3[n_indices, 1:4]
            verts = [[TNODS[0], TNODS[1], TNODS[2]]]
            ax.add_collection3d(Poly3DCollection(verts, alpha=0.5,
                                                  facecolor='cyan', edgecolor='grey'))
 
    for ibnd in range(NBND):
        n_labels  = BOUND[ibnd, 0:2].astype(int)
        n_indices = findlabl(NODSET3, n_labels)
        irang     = [n_indices[0], n_indices[1]]
        ax.plot3D(NODSET3[irang, 1], NODSET3[irang, 2], NODSET3[irang, 3],
                  'k', linewidth=2)
 
    titstr = f' Mode #{imode:3d} has frequency {NF:7.4f} (Hz) '
    ax.set_title(titstr)
 
    ax.view_init(elev=24.5, azim=-32.5)
    ax.set_aspect('equal')
    plt.draw()
    plt.show()
 
    iok = 0
    return iok
