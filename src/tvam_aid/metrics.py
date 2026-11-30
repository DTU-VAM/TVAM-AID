# from tvam_aid.callbacks import RecordMetrics
from tvam_aid.target import Target
import numpy as np

def calcIPDR(x: np.ndarray, target: Target):
    """
    Calculate the In-Part Dose Range (IPDR).

    The IPDR is the difference between the maximum and minimum in-part dose
    values.

    args:
        x: achieved dose field
        target: target geometry and voxel region definitions

    returns:
        IPDR value
    """
    inPart = x[target.regions.inPart]
    return np.amax(inPart) - np.amin(inPart)

def calcPW(x: np.ndarray, target: Target):
    """
    Calculate the Process Window (PW).

    The PW is the difference between the minimum in-part dose and maximum
    out-of-part dose.

    args:
        x: achieved dose field
        target: target geometry and voxel region definitions

    returns:
        PW value
    """
    inPart = x[target.regions.inPart]
    outPart = x[target.regions.outPart]
    return np.amin(inPart) - np.amax(outPart)

def calcVER(x: np.ndarray, target: Target):
    """
    Calculate the Voxel Error Rate (VER).

    The VER is the number of out-of-part voxels with a dose greater than the
    minimum in-part dose normalised by the total number of in-part and
    out-of-part voxels.

    args:
        x: achieved dose field
        target: target geometry and voxel region definitions

    returns:
        VER value
    """
    inPart = x[target.regions.inPart]
    outPart = x[target.regions.outPart]
    nVoxels = np.count_nonzero(target.regions.inPart | target.regions.outPart)
    return np.sum(outPart>=np.amin(inPart)) / nVoxels

def printMetrics(metrics):
    """
    Print the final recorded values of the selected metrics.

    args:
        metrics: metrics callback containing the recorded values
    """
    print('\n=== METRICS ===')
    if 'IPDR' in metrics.names:
        print('{:6}¦ {:.5f}'.format('IPDR', metrics.IPDR[-1]))
    if 'PW' in metrics.names:
        print('{:6}¦ {:.5f}'.format('PW', metrics.PW[-1]))
    if 'VER' in metrics.names:
        print('{:6}¦ {:.5f}'.format('VER', metrics.VER[-1]))

def calcTrimmedMetrics(
        achievedDose: np.ndarray,
        target: Target,
        alphas: np.ndarray):
    """
    Calculate trimmed IPDR and PW for a range of trimming percentages.

    args:
        achievedDose: achieved dose field
        target: target geometry and voxel region definitions
        alphas: total percentages to trim from the dose distributions

    returns:
        Tuple containing arrays of trimmed IPDR and PW values, respectively
    """
    trimmedIPDR = np.array([
        calcTrimmedIPDR(achievedDose, target, percentage)
        for percentage in alphas
    ])

    trimmedPW = np.array([
        calcTrimmedPW(achievedDose, target, percentage)
        for percentage in alphas
    ])
    return trimmedIPDR, trimmedPW

def calcTrimmedIPDR(
        achievedDose: np.ndarray,
        target: Target,
        alpha: float):
    """
    Calculate IPDR after trimming both tails of the in-part dose distribution.

    args:
        achievedDose: achieved dose field
        target: target geometry and voxel region definitions
        alpha: total percentage removed, split equally between both tails
    
    returns:
        Trimmed IPDR value
    """
    if not 0 <= alpha < 50:
        raise ValueError("percentRemoved must be in the range [0, 50).")

    inPart = achievedDose[target.regions.inPart]

    lower = np.percentile(inPart, alpha)
    upper = np.percentile(inPart, 100 - alpha)
    return upper - lower


def calcTrimmedPW(
        achievedDose: np.ndarray,
        target: Target,
        alpha: float):
    """
    Calculate PW after trimming both tails of the in-part dose distribution.

    args:
        achievedDose: achieved dose field
        target: target geometry and voxel region definitions
        alpha: total percentage removed, split equally between both tails
    
    returns:
        Trimmed PW value
    """
    if not 0 <= alpha < 50:
        raise ValueError("alpha must be in the range [0, 50).")

    inPart = achievedDose[target.regions.inPart]
    outPart = achievedDose[target.regions.outPart]

    inPartLower = np.percentile(inPart, alpha)
    outPartUpper = np.percentile(outPart, 100 - alpha)
    return inPartLower - outPartUpper
