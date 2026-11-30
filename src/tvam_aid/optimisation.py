from cil.optimisation.functions import Function, IndicatorBox
from cil.optimisation.algorithms import FISTA
from tvam_aid.target import Target
from tvam_aid.operators import TVAMOperator
from tvam_aid.configuration import RunConfig
import numpy as np

def nonNegativityConstraint():
    """
    Create a CIL constraint enforcing non-negative projection intensities.

    resturns:
        CIL IndicatorBox with a lower bound of zero
    """
    return(IndicatorBox(lower=0.0, upper=np.inf))

def runOptimisation(
        objective: Function,
        constraint: IndicatorBox,
        target: Target,
        tvamOperator: TVAMOperator,
        config: RunConfig = None,
        callbacks: list = []):
    """
    Solve the TVAM optimisation problem using FISTA.
    
    args:
        objective: objective funciton to minimise
        constraint: contraint on the projection intensities
        target: target geometry and voxel region definitions
        tvamOperator: forward and adjoint operators for dose computation
        config: run configuration specifying the projection angles and
            computational device (cpu or gpu), uses the default configuration
            if None 
        callbacks: callbacks to be executed during optimisation
    
    returns:
        Tuple containing the optimised illumination plan and corresponding
        achieved dose field
    """
    if config is None:
        config = RunConfig()
        
    sinogram = tvamOperator.A.direct(target.image)
    initialIlluminationPlan = sinogram.geometry.allocate()
    
    optimisation = FISTA(
        f = objective,
        g = constraint,
        initial = initialIlluminationPlan,
        max_iteration = config.numIters,
    )
    
    optimisation.run(config.numIters, callbacks=callbacks)
    
    illuminationPlan = optimisation.solution
    achievedDose = tvamOperator.AT.direct(illuminationPlan)

    return illuminationPlan, achievedDose
