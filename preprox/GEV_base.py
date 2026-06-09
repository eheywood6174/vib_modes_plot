"""
GEV_base

Generates a model for the base platform.
The platform comprises three types of component:
BASEPLATE ... 1 off
STAND     ... 4 off
WEB       ... 2 off
"""

import numpy as np
import os
import shutil
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from findlabl import findlabl
from plot_edge import plot_edge
from add_patch import add_patch

#Materials Table (label, rho, YM, nu, t)
#501 = Baseplate material
#601 = Stand material
#701 = Web material
MATTABL = np.array([(501, 2500.0, 80E9,  0.285, 180.0E-3),
                    (601, 7800.0, 210E9, 0.285, 50.0E-3),
                    (701, 7800.0, 210E9, 0.285, 24.0E-3)])
DSCRTABL = np.zeros(10)

#Parameters
H_Width = 0.6 #Half-width of the base
Hght_Ax = 0.8 #Height of axis
Hght_Wb = 0.5 #Height of web

#Create the set of nodes on the baseplate (y=0 for all)
x_arr = H_Width*np.array([-1.0, -0.7, -0.35, 0, 0.35, 0.7, 1.0])
nx = len(x_arr)
z_arr1 = np.array([0.0, 0.12, 0.20, 0.425, 0.650, 0.875, 1.10, 1.180, 1.420])
z_arr2 = np.array([1.500, 1.733, 1.967, 2.200, 2.280, 2.400])
z_arr = np.append(z_arr1, z_arr2)
nz = len(z_arr)
NNOD_BP = nx*nz
NODES_BP = np.zeros([NNOD_BP,4])
knod = -1
for iz in range(nz):
    for ix in range(nx):
        knod +=1
        labl = iz*10 + (ix+1)
        NODES_BP[knod,:] = np.array([labl, x_arr[ix], 0.0, z_arr[iz]])

#Identify the 8 planes of const. z where there are stand plates
isel_z = np.array([1, 2, 6, 7, 8, 9, 12, 13])

#Set yp the first layer of nodes above the BP
x_brr = np.array([-1, 0, 1])*H_Width/2
NNOD_L1 = 3*8
NODES_L1 = np.zeros([NNOD_L1, 4])
knod = -1
for izt in range(8):
    iz = isel_z[izt]
    for ix in range(3):
        knod += 1
        labl = 1000 + iz*10 + (ix+3)
        NODES_L1[knod,:] = np.array([labl, x_brr[ix], Hght_Wb, z_arr[iz]])

#Set up the second layer of (8) nodes above the BP
NNOD_L2 = 8
NODES_L2 = np.zeros([NNOD_L2, 4])
knod = -1
for izt in range(8):
    iz = isel_z[izt]
    knod += 1
    labl = 2000 + iz*10 + 4
    NODES_L2[knod,:] = np.array([labl, 0.0, Hght_Ax, z_arr[iz]])

NODES = np.append(NODES_BP, NODES_L1, 0)
NODES = np.append(NODES, NODES_L2, 0)
NNOD = len(NODES)
for i in range(NNOD):
    print(f'Node #{NODES[i,0]} ... ({NODES[i,1]:7.4f}, {NODES[i,2]:7.4f}, {NODES[i,3]:7.4f})')

#Set up BP elements
topo1 = np.array([1, 2, 11, 12])
NELE_BP = 6*14
ELESET_BP = np.zeros([NELE_BP, 10])
kele = -1
for iz in range(14):
    for ix in range(6):
        kele += 1
        ELESET_BP[kele,:2] = np.array([4, 501])
        ELESET_BP[kele,2:6] = topo1
        topo1 += 1
    
    topo1 -= 6 #Rewind to start of row
    topo1 += 10 #Index along to next row

#Set up the stand rectangular elements (16 off)
ELESET_ST1 = np.zeros([16,10])
kele = -1
for izt in range(8):
    iz = isel_z[izt]
    jz = iz*10
    kele += 1
    ELESET_ST1[kele,:2] = np.array([4, 601])
    ELESET_ST1[kele,2:6] = np.array([3, 4, 1003, 1004]) + jz
    kele += 1
    ELESET_ST1[kele,:2] = np.array([4, 601])
    ELESET_ST1[kele,2:6] = np.array([4, 5, 1004, 1005]) + jz

#Set up the stand triangular elements (32 off)
ELESET_ST2 = np.zeros([32,10])
kele = -1
for izt in range(8):
    iz = isel_z[izt]
    jz = iz*10
    kele += 1
    ELESET_ST2[kele,:2] = np.array([3, 601])
    ELESET_ST2[kele,2:5] = np.array([2, 3, 1003]) + jz
    kele += 1
    ELESET_ST2[kele,:2] = np.array([3, 601])
    ELESET_ST2[kele,2:5] = np.array([5, 6, 1005]) + jz
    kele += 1
    ELESET_ST2[kele,:2] = np.array([3, 601])
    ELESET_ST2[kele,2:5] = np.array([1003, 1004, 2004]) + jz
    kele += 1
    ELESET_ST2[kele,:2] = np.array([3, 601])
    ELESET_ST2[kele,2:5] = np.array([1004, 1005, 2004]) + jz

#Set up the web elements (all rectangular) (4 off)
ELESET_WB = np.zeros([4,10])
kele = -1
for izt in range(4):
    iz1 = isel_z[izt*2]
    jz1 = iz1*10
    iz2 = isel_z[izt*2 + 1]
    jz2 = iz2*10
    kele += 1
    ELESET_WB[kele,:2] = np.array([4, 701])
    ELESET_WB[kele,2:6] = np.array([jz1+4, jz2+4, jz1+1004, jz2+1004])

ELESET = np.append(ELESET_BP, ELESET_ST1, 0)
ELESET = np.append(ELESET, ELESET_ST2, 0)
ELESET = np.append(ELESET, ELESET_WB, 0)

#Create some boundary links around the baseplate
NBND_BP = 40
BOUND_BP = np.zeros([NBND_BP,2])
kbnd = -1
for ix in range(nx-1):
    kbnd += 1
    BOUND_BP[kbnd,:] = np.array([ix+1, ix+2])

for iz in range(nz-1):
    kbnd += 1
    jz = iz*10
    BOUND_BP[kbnd,:] = np.array([jz+7, jz+17])

jz = (nz-1)*10
for ix in range(nx-1):
    kx = 8 - (ix+1)
    kbnd += 1
    BOUND_BP[kbnd,:] = np.array([jz+kx, jz+kx-1])

for iz in range(nz-1):
    kz = nz - iz
    kbnd += 1
    jz = (kz-1)*10
    BOUND_BP[kbnd,:] = np.array([jz+1, jz-9])

#Create some boundary links around the edges of the stands
NBND_ST = 32
BOUND_ST = np.array([
    [  12, 1013],
    [1013, 2014],
    [2014, 1015],
    [1015,   16],
    [  22, 1023],
    [1023, 2024],
    [2024, 1025],
    [1025,   26],
    [  62, 1063],
    [1063, 2064],
    [2064, 1065],
    [1065,   66],
    [  72, 1073],
    [1073, 2074],
    [2074, 1075],
    [1075,   76],
    [  82, 1083],
    [1083, 2084],
    [2084, 1085],
    [1085,   86],
    [  92, 1093],
    [1093, 2094],
    [2094, 1095],
    [1095,   96],
    [ 122, 1123],
    [1123, 2124],
    [2124, 1125],
    [1125,  126],
    [ 132, 1133],
    [1133, 2134],
    [2134, 1135],
    [1135,  136]
])

#Create some boundary links around the edges of the webs
NBND_WB = 8
BOUND_WB = np.array([
    [  14,   24],
    [  24, 1024],
    [1024, 1014],
    [1014,   14],
    [  64,   74],
    [  74, 1074],
    [1074, 1064],
    [1064,   64]
])

BOUND = np.append(BOUND_BP, BOUND_ST, 0)

#Transform the nodes by rotating about the Y-axis
Alfa_x = np.pi/2
Rot3x3x = np.array([
    [1, 0, 0],
    [0, np.cos(Alfa_x), np.sin(Alfa_x)],
    [0, -1*np.sin(Alfa_x), np.cos(Alfa_x)]
])
Alfa_y = 0
Rot3x3y = np.array([
    [np.cos(Alfa_y), 0, -1*np.sin(Alfa_y)],
    [0, 1, 0],
    [np.sin(Alfa_y), 0, np.cos(Alfa_y)]
])
Alfa_z = np.pi/2
Rot3x3z = np.array([
    [np.cos(Alfa_z), np.sin(Alfa_z), 0],
    [-1*np.sin(Alfa_z), np.cos(Alfa_z), 0],
    [0, 0, 1]
])
Rot3x3 = Rot3x3x@Rot3x3y@Rot3x3z
BigRot = np.block([
    [1,               np.zeros([1,3])],
    [np.zeros([3,1]),          Rot3x3]
])
NODES1 = NODES@BigRot

#Now plot the wire-frame view
NODESET = NODES1

for i in range(len(BOUND)):
    for label in BOUND[i,:]:
        if not np.any(np.isclose(NODESET[:,0], label)):
            print(f"BOUND row {i}: label {label} not found in NODESET")



fig = plt.figure(2)
plt.clf()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(NODESET[:,1], NODESET[:,2], NODESET[:,3], c='r', marker='o')

Nele = len(ELESET)

for iele in range(Nele):
    e_type = ELESET[iele,0]

    if e_type == 8:
        n_labels = ELESET[iele, 2:10]
        n_indices = findlabl(NODESET, n_labels)
        for i, j in [(0,4),(4,1),(1,6),(6,3),(3,7),(7,2),(2,5),(5,0)]:
            plot_edge(ax, NODESET, n_indices, i, j)

    elif e_type == 6:
        n_labels = ELESET[iele, 2:8]
        n_indices = findlabl(NODESET, n_labels)
        for i, j in [(0,3),(3,1),(1,5),(5,2),(2,4),(4,0)]:
            plot_edge(ax, NODESET, n_indices, i, j)

    elif e_type == 4:
        n_labels = ELESET[iele, 2:6]
        n_indices = findlabl(NODESET, n_labels)
        for i, j in [(0,1),(1,3),(3,2),(2,0)]:
            plot_edge(ax, NODESET, n_indices, i, j)

    elif e_type == 3:
        n_labels = ELESET[iele, 2:5]
        n_indices = findlabl(NODESET, n_labels)
        for i, j in [(0,1),(1,2),(2,0)]:
            plot_edge(ax, NODESET, n_indices, i, j)

NBND = len(BOUND)
for ibnd in range(NBND):
    n_labels = BOUND[ibnd, 0:2]
    n_indices = findlabl(NODESET, n_labels)
    irang = [n_indices[0], n_indices[1]]
    ax.plot3D(NODESET[irang,1], NODESET[irang,2], NODESET[irang,3], 'g', linewidth=3)

ax.set_aspect('equal')

#Now plot the faceted view
fig = plt.figure(3)
plt.clf()
ax = fig.add_subplot(111, projection='3d')

ax.plot3D(np.mean(NODESET[:,1]), np.mean(NODESET[:,2]), np.mean(NODESET[:,3]), 'w.')

Nele = len(ELESET)

for iele in range(Nele):
    e_type = ELESET[iele,0]

    if e_type == 8:
        n_labels = ELESET[iele, 2:10]
        n_indices = findlabl(NODESET, n_labels)
        TNODS = NODESET[n_indices, 1:4]
        
        tx = (np.sum(TNODS[[0,1,2,3], 0]) + np.sum(TNODS[[4,5,6,7], 0]) * 4) / 20
        ty = (np.sum(TNODS[[0,1,2,3], 1]) + np.sum(TNODS[[4,5,6,7], 1]) * 4) / 20
        tz = (np.sum(TNODS[[0,1,2,3], 2]) + np.sum(TNODS[[4,5,6,7], 2]) * 4) / 20

        add_patch(ax,
            [TNODS[0,0], TNODS[4,0], tx, TNODS[5,0]],
            [TNODS[0,1], TNODS[4,1], ty, TNODS[5,1]],
            [TNODS[0,2], TNODS[4,2], tz, TNODS[5,2]])

        add_patch(ax,
            [TNODS[4,0], TNODS[1,0], TNODS[6,0], tx],
            [TNODS[4,1], TNODS[1,1], TNODS[6,1], ty],
            [TNODS[4,2], TNODS[1,2], TNODS[6,2], tz])

    elif e_type == 6:
        n_labels = ELESET[iele, 2:8]
        n_indices = findlabl(NODESET, n_labels)
        TNODS = NODESET[n_indices, 1:4]

    elif e_type == 4:
        n_labels = ELESET[iele, 2:6]
        n_indices = findlabl(NODESET, n_labels)
        TNODS = NODESET[n_indices, 1:4]
        add_patch(ax,
            [TNODS[0,0], TNODS[1,0], TNODS[3,0], TNODS[2,0]],
            [TNODS[0,1], TNODS[1,1], TNODS[3,1], TNODS[2,1]],
            [TNODS[0,2], TNODS[1,2], TNODS[3,2], TNODS[2,2]])

    elif e_type == 3:
        n_labels = ELESET[iele, 2:5]
        n_indices = findlabl(NODESET, n_labels)
        TNODS = NODESET[n_indices, 1:4]
        add_patch(ax,
            [TNODS[0,0], TNODS[1,0], TNODS[2,0]],
            [TNODS[0,1], TNODS[1,1], TNODS[2,1]],
            [TNODS[0,2], TNODS[1,2], TNODS[2,2]])

for ibnd in range(len(BOUND)):
    n_labels = BOUND[ibnd, 0:2]
    n_indices = findlabl(NODESET, n_labels)
    idx = [n_indices[0], n_indices[1]]
    ax.plot3D(NODESET[idx,1], NODESET[idx,2], NODESET[idx,3], 'k', linewidth=3)

ax.set_aspect('equal')
plt.show()

#Reset the nodes to the original ones
NODESET = NODES

#Save data tp relevant locations

np.savez('structure', NODESET=NODESET, ELESET=ELESET, MATTABL=MATTABL, DSCRTABL=DSCRTABL,
         BOUND=BOUND)

#Useful intermediate variables
solutn_path = os.path.join('..', 'solutn')
postprox_path = os.path.join('..', 'postprox')

#Check that the solutn and postprox folders exist, create them if they don't
if os.path.exists(solutn_path) == False:
    os.mkdir(solutn_path)

if os.path.exists(postprox_path) == False:
    os.mkdir(postprox_path)

#Copy structure.npz to solutn and postprox folders
for dest_dir in [solutn_path, postprox_path]:
    shutil.copy('structure.npz', dest_dir)