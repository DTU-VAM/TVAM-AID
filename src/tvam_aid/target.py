from dataclasses import dataclass
from cil.framework import ImageData, ImageGeometry
import numpy as np

@dataclass(frozen=True)
class VoxelRegions:
    """
    Boolean masks defining regions of the printing domain.

    attr:
        inPart: voxels belonging to the target geometry
        outPart: voxels outside of the target but within the printing domain
        external: voxels outside of the circular printing domain
    """
    inPart: np.ndarray
    outPart: np.ndarray
    external: np.ndarray

@dataclass(frozen=True)
class Target:
    """
    Container for the target geometry and voxel region definitions.

    attr:
        image: CIL image data representing the target geometry
        regions: boolean masks defining the voxel regions
    """
    image: ImageData
    regions: VoxelRegions

def loadTargetGeometry(path: str):
    """
    Load a binary 2D or 3D target geometry from a NumPy file.

    Creates the CIL image geometry and voxel region definitions used throughout
    the optimisation.

    args:
        path: path to the NumPy (.npy) file containing the binary target

    returns: 
        Target containing the target geometry and voxel region definitions
    """
    targetData = np.load(path).astype(float)
    
    _checkTargetIsBinary(targetData)
    _checkTargetDimensions(targetData)

    if targetData.ndim == 3:
        # for astra order
        targetData = np.transpose(targetData, (2,1,0))

    regions = _getRegionMasks(targetData)
    imageGeometry = _getImageGeometry(targetData)
    
    image = imageGeometry.allocate()
    image.fill(targetData)
    
    return Target(image=image, regions=regions)

def _checkTargetIsBinary(target: np.ndarray):
    """Check the target array is binary."""
    if not np.all((target==0) | (target==1)):
        raise ValueError('Target must contain only binary values 0 and 1')

def _checkTargetDimensions(target: np.ndarray):
    """Check the target dimension and square x-y cross section"""
    if target.ndim not in (2,3):
        raise ValueError('Target must be a 2D or 3D array')
        
    if target.shape[0] != target.shape[1]:
            raise ValueError(
                'Target cross section must have equal x and y dimensions'
            )

def _getRegionMasks(array: np.ndarray):
    """Create the in-part, out-of-part, and external region voxel masks."""
    circleMask = getCircleMask(array)
    regions = VoxelRegions(
        inPart = np.logical_and(array>0, circleMask),
        outPart = np.logical_and(array<1, circleMask),
        external = np.logical_not(circleMask),
    )
    return regions

def _getImageGeometry(array: np.ndarray):
    """Create the CIL image geometry that describes the target volume."""
    xDim = array.shape[-1]
    if array.ndim == 2:
        nVoxels = xDim*xDim
        ig = ImageGeometry(
            voxel_num_x = xDim,
            voxel_num_y = xDim,
            voxel_size_x = 1/nVoxels,
            voxel_size_y = 1/nVoxels
        )
    elif array.ndim == 3:
        zDim = array.shape[0]
        nVoxels = xDim*xDim*zDim
        ig = ImageGeometry(
            voxel_num_x = xDim,
            voxel_num_y = xDim,
            voxel_num_z = zDim,
            voxel_size_x = 1/nVoxels,
            voxel_size_y = 1/nVoxels,
            voxel_size_z = 1/nVoxels
        )
    return ig

def clipToCircle(array: np.ndarray):
    """
    Set values outside the circular printing domain to zero.

    Assumes that the array given is the bounding box of the circular printing
    domain.
    
    args:
        array: 2D or 3D array to clip
    
    returns:
        Copy of the array with external voxels set to zero
    """
    clipped = array.copy()
    clipped[~getCircleMask(array)] = 0
    return clipped

def getCircleMask(array: np.ndarray):
    """
    Create a boolean mask for the circular printing domain.

    Assumes that the array given is the bounding box of the circular printing
    domain.
    
    args:
        array: 2D or 3D array defining the mask dimensions

    returns:
        Boolean array identifying voxels within the printing domain
    """
    xDim = array.shape[-1]
    circleY, circleX = np.meshgrid(
            np.linspace(-1,1,xDim),
            np.linspace(-1,1,xDim)
        )
    r = (circleX**2 + circleY**2)
    circleMask2D = np.array(r <= 1**2, dtype=bool)

    if array.ndim == 2:
        return circleMask2D
    elif array.ndim == 3:
        return(np.broadcast_to(circleMask2D, array.shape))
