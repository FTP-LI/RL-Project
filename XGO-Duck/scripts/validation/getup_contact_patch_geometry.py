"""Choose each foot's closest attainable pressure-center displacement with its total normal load held fixed."""
import numpy as np
from check_development_support_polygon import nearest_hull


def within_foot_displacements(points,centers,target_loads,capture):
    assert np.all(target_loads>=-1e-6)
    loads=np.maximum(target_loads,0.)
    cop=np.average(centers[:,:2],axis=0,weights=loads)
    error=capture-cop
    motion=[]
    for side in range(2):
        vertices=points[points[:,0]==2+side,1:3].astype(float)
        center=centers[side,:2].astype(float)
        motion.append(nearest_hull(vertices,center+error)-center)
    result=np.asarray(motion)
    remaining=error-np.average(result,axis=0,weights=loads)
    assert np.linalg.norm(remaining)<=np.linalg.norm(error)+1e-6
    return result
