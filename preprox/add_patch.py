"""
add_patch

A convenient function that makes GEV_base tidier
"""

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def add_patch(ax, x, y, z):
    verts = [list(zip(x,y,z))]
    poly = Poly3DCollection(verts, facecolor='cyan', edgecolor='black')
    ax.add_collection3d(poly)