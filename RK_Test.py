import numpy as np 
import matplotlib.pyplot as plt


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

def solve_RK4(y_int, derivative_funtion, N = 20,  Start = 0, End = 1, Uniform = True):
    y = np.zeros(N)
    y[0] = y_int
    if Uniform:
        t= np.linspace(Start,End,N)
        tau = t[1] - t[0]
        for i in range(1,N):   
            k1 = derivative_funtion(t[i-1],y[i-1])
            k2 = derivative_funtion(t[i-1] + tau/2, y[i-1] + k1*tau/2)
            k3 = derivative_funtion(t[i-1] + tau/2, y[i-1] + k2*tau/2)
            k4 = derivative_funtion(t[i-1]+tau, y[i-1] + k3*tau)

            y[i] = y[i-1] + tau * ((k4 + k1) + (k2 + k3)*2)/6

    time = np.linspace(Start,End,N)

    plt.plot(time, y, '--', label = f'numerical solution with RK4 (N = {N})')
    plt.grid()
    plt.legend()       

def solve_Dobri54():
    return None



#example function fro DGL y' = f(y)
def exp_der(t,y, m = 6):
    return m*y
def poly(t,y,a=0,b=2,c=1):
    return a*t**2 + b*t + c



#high resolution time steps for explicit known solution
time_high = np.linspace(0,1,1000)
y_ex = time_high**2 + time_high

plt.figure(1)

plt.subplot(211)
plt.plot(time_high, y_ex, label = r'$f(x) = x^2 + x$')
solve_RK4(y_int=0, derivative_funtion=poly)


#high resolution time steps for explicit function
time_high = np.linspace(0,1,1000)
y_ex2 = np.exp(6*time_high)

plt.subplot(212)
plt.plot(time_high, y_ex2, label = r'$f(x) = e^{6x}$')
solve_RK4(y_int=1, derivative_funtion= exp_der)
plt.show()
