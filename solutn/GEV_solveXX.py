import numpy as np
import scipy.sparse
import scipy.linalg
import matplotlib.pyplot as plt

from elemat8 import elemat8
from elemat6 import elemat6
from elemat4 import elemat4
from elemat3 import elemat3
from findlabl import findlabl
from GEV_plotmode import GEV_plotmode

"""
GEV_solve

This script is specifically for analysing the structure generated
by GEV_base (in preprox). This is the system described in stucture.npz
"""

#Load and store data
data = np.load('structure.npz')
NODESET = data['NODESET']
ELESET = data['ELESET']
MATTABL = data['MATTABL']
DSCRTABL = data['DSCRTABL']
BOUND = data['BOUND']

NNOD = len(NODESET) #Number of nodes in the model
NELE = len(ELESET) #Number of elements in the model
NBND = len(BOUND) #Number of links in the model

F_THRSHLD = 5000.0
MIN_NDOF = 60

NDoF0 = NNOD*6
KM0 = scipy.sparse.lil_matrix((NDoF0, NDoF0))
MM0 = scipy.sparse.lil_matrix((NDoF0, NDoF0))
type_counts = {3:0,4:0,6:0,8:0}
for iele in range(NELE):
    ele_type = int(ELESET[iele,0]) #Extract the element type being created
    type_counts[ele_type] += 1
    mat_labl = [int(ELESET[iele,1])] #Extract the material label for this element

    nod_labs = ELESET[iele,2:(2+ele_type)].astype(int) #Extract the node labels
    nod_inds = findlabl(NODESET, nod_labs).astype(int)
    XYZ = NODESET[nod_inds,1:4] #Dig out the nodal coordinates

    dofmap = np.zeros(6*ele_type, dtype=int)
    kt = 0

    for it in range(ele_type):
        dofmap[kt] = nod_inds[it]*6 + 0;  kt += 1
        dofmap[kt] = nod_inds[it]*6 + 1;  kt += 1
        dofmap[kt] = nod_inds[it]*6 + 2;  kt += 1
        dofmap[kt] = nod_inds[it]*6 + 3;  kt += 1
        dofmap[kt] = nod_inds[it]*6 + 4;  kt += 1
        dofmap[kt] = nod_inds[it]*6 + 5;  kt += 1

    mat_indx = findlabl(MATTABL, mat_labl) #Find the corresponding index
    mprops = MATTABL[mat_indx, 1:5][0] #Dig out the density and elastic properties

    # Diagnostic variables
    i_have_written_4 = 0
    i_have_written_3 = 0

    if ele_type == 8:
    #    mat_indx = findlabl(MATTABL, mat_labl)             # Find the corresponding index.
    #    mprops   = MATTABL[mat_indx, 1:5]                  # Dig out the density and elastic properties.
        KT, MT, _   = elemat8(XYZ, mprops, 0)                 # Fast 8-node element matrix builder.
    elif ele_type == 6:
    #    mat_indx = findlabl(MATTABL, mat_labl)             # Find the corresponding index.
    #    mprops   = MATTABL[mat_indx, 1:5]                  # Dig out the density and elastic properties.
        KT, MT, _   = elemat6(XYZ, mprops, 0)                 # Fast 6-node element matrix builder.
    elif ele_type == 4:
    #    mat_indx = findlabl(MATTABL, mat_labl)                                  # Find the corresponding index.
    #    mprops   = MATTABL[mat_indx, 1:5]                  # Dig out the density and elastic properties.
        KT, MT, _   = elemat4(XYZ, mprops, 0)                 # Fast 4-node element matrix builder.
        if i_have_written_4==0:
            i_have_written_4 = 1
            KTvctrzd = np.reshape(KT,(24*24,1))
            MTvctrzd = np.reshape(MT,(24*24,1))
            KTMTvctrzd = np.hstack([KTvctrzd,MTvctrzd])
            with open("First4NodElem.txt","w") as fp:
                [fp.write(f'{KTMTvctrzd[i,0]:+10e}    {KTMTvctrzd[i,1]:+10e}\n')
                 for i in range(len(KTMTvctrzd))]
    elif ele_type == 3:
    #    mat_indx = findlabl(MATTABL, mat_labl)             # Find the corresponding index.
    #    mprops   = MATTABL[mat_indx, 1:5]                  # Dig out the density and elastic properties.
        KT, MT, _   = elemat3(XYZ, mprops, 0)                 # Fast 3-node element matrix builder.
        if i_have_written_3==0:
            i_have_written_3 = 1
            KTvctrzd = np.reshape(KT,(18*18,1))
            MTvctrzd = np.reshape(MT,(18*18,1))
            KTMTvctrzd = np.hstack([KTvctrzd,MTvctrzd])
            with open("First3NodElem.txt","w") as fp:
                [fp.write(f'{KTMTvctrzd[i,0]:+10e}    {KTMTvctrzd[i,1]:+10e}\n')
                 for i in range(len(KTMTvctrzd))]
    #ix = np.ix_(dofmap, dofmap)
    #KM0[ix] = KM0[ix] + KT
    #MM0[ix] = MM0[ix] + MT
    for i, gi in enumerate(dofmap):
        for j, gj in enumerate(dofmap):
            KM0[gi,gj] += KT[i,j]
            MM0[gi,gj] += MT[i,j]
    print(f' Element #{iele + 1} of {NELE} merged ')

K0vctrzd = KM0.toarray().flatten(order='F').reshape(-1,1)
M0vctrzd = MM0.toarray().flatten(order='F').reshape(-1,1)
K0M0vctrzd = np.hstack([K0vctrzd[:10000],M0vctrzd[:10000]])
with open("BigMats0.txt","w") as fp:
    [fp.write(f'{K0M0vctrzd[i,0]:+10e}      {K0M0vctrzd[i,1]:+10e}\n')
     for i in range(len(K0M0vctrzd))]
# --- Now identify DoFs with some stiffness and retain only these. ---
KM0  = KM0.tocsr()
MM0  = MM0.tocsr()
KM0D = np.array(KM0.diagonal(), dtype=float)
genuine_zeros = KM0D<1.0
#^^^^^^^^^^^^
#############
#############
#HARDCODED!!!
#############
#############
KM0D[genuine_zeros] = 0.0 # Treat near-zero values as exactly zero (matching MATLAB behaviour)
zero_dofs = np.where(KM0D == 0.0)[0]
mnDM0D = np.mean(KM0D[KM0D>0.0]) # Compute mean only from nonzero entries (matching MATLAB behaviour)
ndof   = KM0.shape[0]
threshold = 1E-10*mnDM0D
print(f'threshold={threshold}')
#lvdofs = np.where(KM0D > 1E-10 * mnDM0D)[0]   # Indices of live DoFs (0-based)
solve_dofs = np.where(KM0D>threshold)[0] #AI: DoFs with stiffness, used for eigenvalue solve
lvdofs = np.where(genuine_zeros|(KM0D>threshold))[0] #AI: all liove DoFs including zero-stiffness free DoFs, used for U56
KM1 = np.array(KM0[np.ix_(solve_dofs, solve_dofs)].toarray())   # Get reduced stiffness matrix.
MM1 = np.array(MM0[np.ix_(solve_dofs, solve_dofs)].toarray())   # Get reduced mass matrix.

# --- Generate 6 Rigid-Body modes {sway, heave, surge, pitch, yaw, roll}
U6 = np.zeros((NNOD * 6, 6))                              # Initialisation.
U6[0::6, 0] += 1                                          # Sway motion  (+x translation)
U6[1::6, 1] += 1                                          # Heave motion (+y translation)
U6[2::6, 2] += 1                                          # Surge motion (+z translation)
U6[3::6, 3] += 1                                          # Pitch motion (+x rotation)
U6[2::6, 3] += NODESET[:, 2]                              # Pitch motion (+x rotn)
U6[1::6, 3] -= NODESET[:, 3]                              # Pitch motion (+x rotn)
U6[4::6, 4] += 1                                          # Yaw motion (+y rotation)
U6[0::6, 4] += NODESET[:, 3]                              # Yaw motion (+y rotn)
U6[2::6, 4] -= NODESET[:, 1]                              # Yaw motion (+y rotn)
U6[5::6, 5] += 1                                          # Roll motion (+z rotation)
U6[1::6, 5] += NODESET[:, 1]                              # Roll motion (+z rotn)
U6[0::6, 5] -= NODESET[:, 2]                              # Roll motion (+z rotn)
V6 = U6[solve_dofs, :]                                    #AI: Select only the live DoFs.
# --- Now orthonormalise the RB modes. ---
for imod_RB in range(6):
    vt = V6[:, imod_RB]
    norm = np.sqrt(vt @ MM1 @ vt)
    vt = vt / norm                                        # Normalise
    for jmod_RB in range(imod_RB + 1, 6):                 # Orthogonalise
        wt = V6[:, jmod_RB]                               # Pick out the second vector.
        wt = wt - vt * (vt.T @ MM1 @ wt)                    # Remove component of first vector.
        V6[:, jmod_RB] = wt                               # Store that second vector again.
    V6[:, imod_RB] = vt
V6M1V6  = V6.T @ MM1 @ V6
checkerr = np.max(np.abs(V6M1V6 - np.eye(6)))
print(f' Rigid-body modes ortho-normalised: error = {checkerr:7.4g} ')
 
# --- Now find a basis for the non-rigid-body modes. ---
TM12 = scipy.linalg.null_space(V6.T @ MM1)                # This is the basis of non-RB modes.
KM2  = TM12.T @ KM1 @ TM12                                # This is the transformed stiffness matrix.
MM2  = TM12.T @ MM1 @ TM12                                # This is the transformed stiffness matrix.
print(f'solve_dofs: {len(solve_dofs)}')
print(f'V6 shape: {V6.shape}')
print(f'TM12 shape: {TM12.shape}')
print(f'KM2 shape: {KM2.shape}')
print(f'MM2 shape: {MM2.shape}')
print(f'KM2 trace: {np.trace(KM2):.6g}')
print(f'MM2 trace: {np.trace(MM2):.6g}')
# --- Now solve the eigenvalue problem for the non-RB modes. ---
L_eig, U_eig = scipy.linalg.eigh(KM2, MM2)
#i_s   = np.argsort(L_eig.real)
#DL_s  = L_eig.real[i_s]
DL_50 = L_eig[:50]
NF_50 = np.sqrt(np.abs(DL_50)) / (2 * np.pi)
plt.plot(NF_50)
plt.show()
U_50  = TM12 @ U_eig[:, :50]
 
# --- Check diagonality of U50'*MM1*U_50. ---
UMU  = U_50.T @ MM1 @ U_50
DUMU = np.diag(UMU)
U_50 = U_50 @ np.diag(DUMU**(-0.5))
checkerr = np.max(np.abs(UMU - np.diag(DUMU)))
print(f' Diagonality of (Ut*M*U): error = {checkerr:7.4g} ')
 
# --- Check mass-normalisation of U50'*MM1*U_50. ---
UMU  = U_50.T @ MM1 @ U_50
DUMU = np.diag(UMU)
checkerr = np.max(np.abs(DUMU - 1))
print(f' Unity diagonals of (Ut*M*U): error = {checkerr:7.4g} ')
input(' Paused ')
 
# --- Now assemble the RB and non-RB modes.
U56 = np.zeros((NNOD * 6, 56))                             # Re-initialise U6.
U56[solve_dofs, 0:6]  = V6                           #AI: Install the RB modes at full length.
U56[solve_dofs, 6:56] = U_50                               #AI: Install non-RB modes at full length.
UMU  = U56.T @ MM0 @ U56
DUMU = np.diag(UMU)
XUMU = UMU - np.eye(56)
sum_off_diags_UMU = np.sum(np.abs(XUMU)) / np.sum(DUMU)
print(f' Max error in (Ut*M*U) = {sum_off_diags_UMU:7.4g} ')
UKU  = U56.T @ KM0 @ U56
DUKU = np.diag(UKU)
XUKU = UKU - np.diag(DUKU)                                 # Pick out the off-diagonal components
sum_off_diags_UKU = np.sum(np.abs(XUKU)) / np.sum(DUKU)
print(f' Max error in (Ut*K*U) = {sum_off_diags_UKU:7.4g} ')
 
# --- Check structure mass. ---
tv0 = np.zeros(ndof)
tv0[0::6] = 1
mass_x = tv0 @ MM0 @ tv0
tv0 = np.zeros(ndof)
tv0[1::6] = 1
mass_y = tv0 @ MM0 @ tv0
tv0 = np.zeros(ndof)
tv0[2::6] = 1
mass_z = tv0 @ MM0 @ tv0
print(f' Structure mass (from x-translation) = {mass_x:8.2f} (kg)')
print(f' Structure mass (from y-translation) = {mass_y:8.2f} (kg)')
print(f' Structure mass (from z-translation) = {mass_z:8.2f} (kg)')
 
# ---
for imode in range(20):
    print(f' Displaying mode #{imode + 1:3d}:  \n')
    Vvec = U56[:, imode]                                   # Extract the modal vector.
    plt.figure(1); plt.clf()
    if imode < 6:
        NF = 0.0
    else:
        NF = NF_50[imode - 6]
    iok = GEV_plotmode(NODESET, ELESET, BOUND, (np.pi/2), 0, (np.pi/2), Vvec, imode + 1, NF)
    input(' Press <Ret> to continue : ')
