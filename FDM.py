import numpy as np 
import matplotlib.pyplot as plt

#2D
N = 1000 # N x N grid
h = 1/(N-1)
Grid = np.zeros(shape=(N,N))

# numerical differences calcultaed as operators.
#returns function that evaluate the derivative of the function at index
# instead of evaluating and returning just a value 
def cent_der(func,axis = 0):
    def der_func(index=(0,0)): 
        if index[axis] == 0 or index[axis] == N-1:
            raise Exception('Cannot evaluate central derivative at Edge Point')
        fx_up = func(Grid[index[0] + int(axis ==0)][index[1] + int(axis ==1)])
        fx_down = func(Grid[index[0] - int(axis ==0)][index[1] - int(axis ==1)])
        return (fx_up - fx_down)/(2*h)
    return der_func

def up_der(func, axis = 0):
    def der_func(index=(0,0)): 
        if index[axis] == N-1:
                raise Exception('Cannot evaluate upper derivative at Edge Point')
        fx_up = func(Grid[index[0] + int(axis ==0)][index[1] + int(axis ==1)])
        fx = func(Grid[index[0]][index[1]])
        return (fx_up - fx) * (N-1)
    return der_func

def down_der(func, axis = 0):
    def der_func(index=(0,0)): 
        if index[axis] == 0:
                raise Exception('Cannot evaluate lower derivative at Edge Point')
        fx_down = func(Grid[index[0] - int(axis ==0)][index[1] - int(axis ==1)])
        fx = func(Grid[index[0]][index[1]])
        return (fx - fx_down) * (N-1)
    return der_func

def lap(func):
    der_func2_0 = up_der(down_der(func, axis=0), axis=0)
    der_func2_1 = up_der(down_der(func, axis=1), axis=1)
    def tot_der_func(index = (0,0)):
        return der_func2_0(index=index) + der_func2_1(index=index)
    return tot_der_func
