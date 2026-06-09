"""
plot_edge

A convenient function that makes GEV_base tidier
"""

def plot_edge(ax, NODESET, n_indices, i, j):
    irang = [n_indices[i], n_indices[j]]
    ax.plot3D(NODESET[irang,1], NODESET[irang,2], NODESET[irang,3], 'b')