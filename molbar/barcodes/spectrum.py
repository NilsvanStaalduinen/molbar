
import numpy as np

def refine_spectrum(spectrum):

    for i, eps in enumerate(spectrum):

        deceps = np.abs(eps-int(eps))

        dev = deceps - 0.5

        if eps < 0.0 and dev > 0.0 and dev < 1e-2:

            spectrum[i] = int(eps) + 0.5

        elif eps > 0.0 and dev < 0.0 and np.abs(dev) < 1e-2:

            spectrum[i] = int(eps) + 0.5
                
    return spectrum