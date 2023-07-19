
import numpy as np

def refine_spectrum(spectrum):

    for i, eps in enumerate(spectrum):

        if eps < 0.0:

            dev = -0.5 - (eps - int(eps))

            if np.abs(dev) < 1e-2:

                spectrum[i] = int(eps) - 0.5

        else:

            dev = 0.5 - (eps - int(eps))

            if dev < 1e-2:

                spectrum[i] = int(eps) + 0.5

    return spectrum