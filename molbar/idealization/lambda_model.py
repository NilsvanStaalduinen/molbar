import numpy as np

class LambdaModel:

    def __init__(self) -> None:
        
        pass

    def model_lambda(self):

        if self.alam == 1.0:

            tmplam = self.model_lambda_quad()

        else:

            tmplam = self.model_lambda_cub()

        return tmplam

    def model_lambda_quad(self):

        return -self.slope/(2.0*(self.energy-self.old_energy-self.slope))
    
    def model_lambda_cub(self):

        rhs1=self.energy-self.old_energy-self.alam*self.slope

        rhs2= self.energy2-self.old_energy-self.alam2*self.slope

        a = (rhs1/(self.alam**2)-rhs2/(self.alam2**2))/(self.alam-self.alam2)

        b = ((-self.alam2*rhs1)/(self.alam**2)+(self.alam*rhs2)/(self.alam2**2))/(self.alam-self.alam2)

        if a == 0.0:

            tmplam = -self.slope/(2.0*b)

        else:

            disc = b**2-3.0*a*self.slope


            if disc < 0.0:

                tmplam = 0.5*self.slope

            elif b <= 0.0:

                tmplam = (-b+np.sqrt(disc)/(3.0*a))

            else:

                tmplam = -self.slope/(b+np.sqrt(disc))

        if tmplam > 0.5*self.alam:

            tmplam = 0.5*self.alam 

        return tmplam


    def calc_alamin(self):
    
        test = 0.0

        for i in range(self.ndim):

            temp = np.abs(self.dx[i])/max(np.abs(self.x_old[i]), 1.0)

            if temp > test: 

                test = temp

        if test != 0.0:

            self.alamin = self.tolx/test

        else:

            self.alamin = self.tolx

