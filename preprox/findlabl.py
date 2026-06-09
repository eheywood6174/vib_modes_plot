"""
findlabl

Array <NODES> contains several columns
Column 1 of <NODES> comprises NODE labels
Array <Enodes> is a column of NODE labels
This function determines the corresponding indices
If no corresponding index is found, (-1) is attached
"""

import numpy as np

def findlabl(NODES, Enodes):
    try:
        NEN = len(Enodes)
    except TypeError:
        NEN = 1
    Inodes = np.zeros(NEN, dtype='int')

    for i in range(NEN):
        t = np.abs(NODES[:,0] - Enodes[i]) #Convenient temp. array
        b = np.argmin(t)
        a = t[b]

        if a>0:
            Inodes[i] = -1
        else:
            Inodes[i] = b
    
    if np.any(Inodes == -1):
        print(NODES, Enodes)
        raise ValueError(f"findlabl: could not find nodes {Enodes[Inodes == -1]} in NODESET")

    return(Inodes)