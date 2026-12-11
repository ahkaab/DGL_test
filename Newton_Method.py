import numpy as np

def for_diff(Func, x, axis,Fx = None, h = 0.01):
    # F: R^n -> R^m 
    #Returns array length m of dF/dx_axis
    if axis<0 or not isinstance(axis, int):
        raise Exception(f'axis {axis} for differnce is Non-Integer or negative')
    ei = np.zeros(len(x))
    ei[axis] = 1
    if Fx == None:
        return (Func(x + h*ei) - Func(x))/h
    else:
        Fx_new = Func(x + h*ei)
        if(len(Fx_new) == len(Fx)):
            return (Fx_new - Fx)/h
        else:
            raise Exception('Given Known Value Has Wrong Dimension')
    
def cent_diff(Func, x, axis, h = 0.01):
    # F: R^n -> R^m 
    #Returns array length m of dF/dx_axis
    if axis<0 or not isinstance(axis, int):
        raise Exception(f'axis {axis} for differnce is Non-Integer or negative')
    ei = np.zeros(len(x))
    ei[axis] = 1
    return (Func(x + h*ei) - Func(x - h*ei))/(2*h)

def comp_Jac(Func, x, fast = False):
    if fast:
        Fx = Func(x)
        m = len(Fx)
        n = len(x)
        JacT = np.zeros(shape=(n,m))
        for i in range(len(x)):
            JacT[i] = for_diff(Func=Func, x=x,axis=i,Fx=Fx)
        return JacT.T
    else:
        Fx = Func(x)
        m = len(Fx)
        n = len(x)
        JacT = np.zeros(shape=(n,m))
        for i in range(len(x)):
            JacT[i] = cent_diff(Func=Func, x=x,axis=i)
        return JacT.T

def Hausholder(x):
    k = len(x)
    e1 = np.zeros(k)
    e1[0] = 1
    alpha = np.sign(x[0]) * np.linalg.norm(x)
    v = x - alpha * e1
    if not np.allclose(v,np.zeros(len(v))):
        v = v/np.sqrt(np.dot(v,v))
    
    return (np.identity(k) - 2*np.outer(v,v))


def QR_decomp(A):
    dim = np.shape(A)
    R = np.array(A, dtype=float, copy=True)
    Q = np.identity(dim[0])
    for i in range(dim[1]):
        x = R[i:,i]
        if len(x) == 0:
            break
        Qi = Hausholder(x)
        R[i:,i:] = Qi @ R[i:,i:]
        Q[i:,i:] = Qi @ Q[i:,i:]

    return Q,R
