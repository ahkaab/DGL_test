import numpy as np 
import matplotlib.pyplot as plt
from time import perf_counter
from Newton_Method import Newton_Method

A_DoPri = np.array([[0,0,0,0,0,0,0],[1/5,0,0,0,0,0,0], [3/40,9/40,0,0,0,0,0], 
                  [44/45,-56/15,32/9,0,0,0,0], [19372/ 6561, -25360/2187, 64448/6561, -212/729,0,0,0], 
                  [9017/3168,-355/33,46732/5247,49/176,-5103/18656,0,0], 
                  [35/384,0,500/1113,125/192,-2187/6784,11/84,0]])
c_DoPri = np.array([0,1/5,3/10,4/5,8/9,1,1])
b_Dopri5 = np.array([35/384,0,500/1113,125/192,-2187/6784,11/84,0])
b_Dopri4 =  np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])
bdif = b_Dopri5 - b_Dopri4

A_rad = np.array([[5/12, -1/12], [3/4,1/4]])
c_rad = np.array([1/3, 1])
b_rad = np.array([3/4,1/4])
def solve_Euler(y_int, derivative_funtion, N = 20,  Start = 0, End = 1, Uniform = True, t_array = None):
    y = np.zeros(N)
    y[0] = y_int
    if Uniform:
        t= np.linspace(Start,End,N)
        tau = np.diff(t)
        for i in range(1,N):
            y[i] = y[i-1] + tau[i-1] * derivative_funtion(t[i-1], y[i-1])
    elif t_array != None:
        t = t_array
        tau = np.diff(t)
        for i in range(1,N):
            y[i] = y[i-1] + tau[i-1] * derivative_funtion(t[i-1], y[i-1])
    else:
        raise Exception('No time  array given for non uniform distribution')  
    return y

def solve_Grag(y_int, derivative_funtion, N = 20,  Start = 0, End = 1):
    y = np.zeros(N)
    tau = (End-Start)/(N-1)
    y[0] = y_int
    y[1] = y_int + tau * derivative_funtion(Start,y_int)
    for i in range(2,N):
        y[i] = y[i-2] + 2*tau*derivative_funtion(tau*(i-1), y[i-1])
    return y

def solve_RK4(y_int, derivative_funtion, N = 20,  Start = 0, End = 1, Plot = True):
    y = np.zeros(N)
    y[0] = y_int
    t= np.linspace(Start,End,N)
    tau = t[1] - t[0]
    for i in range(1,N):   
        k1 = derivative_funtion(t[i-1],y[i-1])
        k2 = derivative_funtion(t[i-1] + tau/2, y[i-1] + k1*tau/2)
        k3 = derivative_funtion(t[i-1] + tau/2, y[i-1] + k2*tau/2)
        k4 = derivative_funtion(t[i-1]+tau, y[i-1] + k3*tau)

        y[i] = y[i-1] + tau * ((k4 + k1) + (k2 + k3)*2)/6

    time = np.linspace(Start,End,N)

    if Plot:
        plt.plot(time, y, '--', label = f'numerical solution with RK4 (N = {N})')      

def solve_DoPri54(y_int, derivative_funtion, N_Max = 20,  Start = 0, End = 1, h0 = 0, Plot = True):
    y = [y_int]
    t = [Start]
    h = np.zeros(N_Max+1)
    h[0] = ((End-Start)/20) * int(h0 == 0) + h0
    c = c_DoPri
    a = A_DoPri
    b4 = b_Dopri4
    b5 = b_Dopri5
    k = np.zeros(7)
    TOL = 1e-5
    sec = 0.7

    def solve_k(h):
        for j in range(1,7):
            prev_k_sum = 0
            if j>0:
                for i in range(j):
                    prev_k_sum += a[j][i] * k[i]

            k[j] = derivative_funtion( t = t[l] + c[j]*h, y = y[l] + h*prev_k_sum)

    k[6] = derivative_funtion(t=Start, y=y_int)
    stepcount = 0
    while stepcount < N_Max:
        l = stepcount
        stepcount += 1
        k[0] = k[6]
        h_0 = min(h[l], End - t[l])

        solve_k(h_0)
        err = abs(h_0 * np.dot(k,bdif))
        h_s = np.max([h_0 * (sec * TOL / err)**0.2, h_0/10])
        h_s = np.min([h_s, 2*h_0])
        h_s = min(h_s, End - t[l])
        if err <= TOL:
            t.append(t[l] + h_0)
            h[l+1] = h_s
            y.append ( y[l] + h_0 * np.dot(k,b5))
            if t[l+1] >= End:
                break
            continue

        solve_k(h_s)
        err = abs(h_s * np.dot(k,bdif))
        m=0
        while np.abs(err) >= TOL and m < 100:
            h_old = h_s
            h_s = np.max([h_old * (sec * TOL / err)**0.2, h_old/10])
            h_s = np.min([h_s, 2*h_old])
            solve_k(h_s)
            err = abs(h_s * np.dot(k,bdif))
            m+=1
        if abs(err) >= TOL:
            raise RuntimeError("Step failed to meet the tolerance after 100 retries.")
    
        t.append(t[l] + h_s)
        h[l+1] = h_s
        y.append ( y[l] + h_s * np.dot(k,b5))
        if t[l+1] >= End:
            break

    if Plot:
        plt.plot(t, y, 'o--', label = f'numerical solution with DoPri45 (N = {stepcount})')


def General_IRK(y_int, derivative_funtion, N=20, Start=0, End=1,A=A_DoPri, b=b_Dopri5, c=c_DoPri):
    t = np.linspace(Start, End, N)
    y = np.zeros(N, dtype=complex)
    y[0] = y_int
    h = t[1] - t[0]
    m = len(b)

    for j in range(1, N):
        t_prev, y_prev = t[j - 1], y[j - 1]

        def stage_Function(k):
            return np.array([
                k[i] - derivative_funtion(
                    t=t_prev + c[i] * h,
                    y=y_prev + h * (A @ k)[i]
                )
                for i in range(m)
            ], dtype=complex)

        k_start = np.full(
            m, derivative_funtion(t=t_prev, y=y_prev), dtype=complex
        )
        k_root = Newton_Method(stage_Function, start_value=k_start)
        y[j] = y_prev + h * np.dot(b, k_root)

    return t, y

def solve_Rad(y_int, derivative_funtion, N = 20,  Start = 0, End = 1, Plot = True):
    t, y = General_IRK(y_int=y_int, derivative_funtion= derivative_funtion, N=N, Start=Start, End=End,A = A_rad, b=b_rad,c=c_rad)
    if Plot:
        plt.plot(t, y, '--', label = f'numerical solution with Radau_3 (N = {N})') 

#example function fro DGL y' = f(y)
def exp_der(t,y, m = -6):
    return m*y
def poly(t,y,a=0,b=2,c=1):
    return a*t**2 + b*t + c



#high resolution time steps for explicit known solution
time_high = np.linspace(0,1,1000)
y_ex = time_high**2 + time_high
plt.plot(time_high,np.exp(-6*time_high))
solve_Rad(y_int=1,derivative_funtion=exp_der)
plt.grid()
plt.legend()
plt.show()

'''
DP_times = []
RK4_times = []
for i in range(1000):
    start = perf_counter()
    solve_DoPri54(
    0.0, lambda t, y: 20 * np.exp(-20 * t),
    N_Max=100, Start=0, End=5, h0=0.01, Plot= False)
    elapsed = perf_counter() - start
    DP_times.append(elapsed)
    start = perf_counter()
    solve_RK4(
    0.0, lambda t, y: 20 * np.exp(-20 * t),
    N=100, Start=0, End=5, Plot= False)
    elapsed = perf_counter() - start
    RK4_times.append(elapsed)

print(np.mean(DP_times), np.mean(RK4_times))
'''