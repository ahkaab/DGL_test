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
        JacT = np.zeros(shape=(n,m), dtype=complex)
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
        v /= np.linalg.norm(v)
    
    return (np.identity(k) - 2*np.outer(v,v.conj()))

def QR_decomp(A):
    dim = np.shape(A)
    R = np.array(A, dtype=complex, copy=True)
    Q = np.identity(dim[0])
    for i in range(dim[1]):
        x = R[i:,i]
        if len(x) == 0:
            break
        Qi = Hausholder(x)
        R[i:,i:] = Qi @ R[i:,i:]
        Q[:,i:] = Q[:,i:] @ Qi

    return Q,R

def is_rank_deficient(R,tol = 1e-12 ):
    R_Norm = np.linalg.norm(R)
    dim_max = np.max(R.shape)
    dim_min = np.min(R.shape)
    tau = R_Norm * dim_max * tol
    for i in range(dim_min):
        if tau >= np.abs(R[i,i]):
            return True
    return False

def Newton_Method(Func, start_value, Tol = 1e-13, Max_iteration = 1000, Max_Saves = 20):
    x = np.array(start_value)
    Fx = Func(x)
    n = 0
    def phi_Test(Fx,x,del_x,t,c = 1e-4):
        return ((np.linalg.norm(Func(x + t*del_x))**2)/2 <= (1-c*t) * (np.linalg.norm(Fx)**2)/2)
    while np.linalg.norm(Fx) >= Tol:
        n+=1
        save_attempts = 0
        if n >= Max_iteration:
            raise Exception("Max iteration Count reached before Tolerance")
        Jac = comp_Jac(Func=Func, x=x)
        Q,R = QR_decomp(Jac)
        while is_rank_deficient(R) and save_attempts < Max_Saves:
            rand_vec = (np.random.uniform(-1, 1, size=len(x)) + 1.j*np.random.uniform(-1, 1, size=len(x))) * max(np.linalg.norm(x), 1) *0.01
            x = x + rand_vec
            Fx = Func(x)
            Jac = comp_Jac(Func=Func, x=x)
            Q,R = QR_decomp(Jac)
            save_attempts += 1
        if is_rank_deficient(R):
            raise Exception("R is Rank deficient and could not be saved")
        
        y = -Q.conj().T @ Fx
        del_x =np.linalg.lstsq(R,y)[0]
        passed = False
        for i in range(7):
            ti = 2**(-i)
            if phi_Test(Fx,x,del_x,ti):
                del_x = del_x*ti
                passed = True
                break
        if not passed:
                raise Exception(f"Line search failed at iteration {n}")
        
        x = x+del_x
        Fx = Func(x)
    return x