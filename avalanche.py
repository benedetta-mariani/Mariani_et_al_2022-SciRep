import numpy as np
import matplotlib.pyplot as plt

def sgivent(sizess, durationss):
    tot = [durationss,sizess]

    numdur = np.sort(list(set(durationss)))
    sdit = [[] for i in range(len(numdur))]
    for i in range(len(numdur)):
        for z in range(len(durationss)):
            if tot[0][z] == numdur[i]:
                sdit[i].append(tot[1][z])
    medie = []
    std = []

    for i in range(len(sdit)):
        medie.append(np.mean(sdit[i]))
        std.append(np.std(sdit[i])/np.sqrt(len(sdit[i])))
        
    return numdur,medie,std

def delta(alpha, salpha, tau, stau):
    return (alpha - 1)/(tau -1), np.sqrt((1/(tau -1))**2*salpha**2+ ((1-alpha)/(tau -1)**2)**2*stau**2)


def events(sample):
    """ Parameters
    --------
    sample : discretized array of recorded voltages
    
    Returns
    --------
    n : # of events in each temporal frame
    """
    if sample.ndim > 2:
        sample = sample.reshape(sample.shape[0],-1)
    if sample.shape[1] > sample.shape[0]:
        raise Exception('Error, the array must be transposed (first dimension should be time')
    n = np.array(np.sum(sample, axis = 1), dtype = int)
    return n 

def avinterv(n): 
    """ Parameters
    --------
    n : # of events in each temporal frame
    
    Returns
    --------
    avinterv : average inter event interval 
    """
    if n.ndim > 1:
        raise Exception('Error! array must be one-dimensional')
    else:
        idx = np.where(n > 0)[0]
        intertempi = idx[1:] - idx[:-1] 
        avinterv = int(round(np.mean(intertempi)))
    return avinterv


def binning(n, interv): 
    """
    Bins the data with the temporal bin "interv" and detects avalanches (one avalanche ends when an empty bin is found)
    
    Parameters
    n : # of events in each temporal frame (returned by the function "events")
    interv : temporal bin. Typical width is the one of the average inter event interval (returned by "avinterv")
    --------
    Returns
    --------
    A list containing the sizes of the avalanches and a list containing the durations of the avalanches.
    """
    if n.ndim > 1:
        raise Exception('Error! array must be one-dimensional')
    
    if len(n)%interv > 0:
    
        add = (int(len(n)/interv) + 1)* interv - len(n)
        n = n.tolist()
        for i in range(add):
            n = n + [0]
        
    n = np.asarray(n).reshape(int(len(n)/interv), interv)
    
    new = np.array(np.sum(n,axis = 1),dtype = int)
    
    init = []
    end = []
 
    prova = new>0
    
    if prova[0] == True:
        init.append(0)
        
    
        
    for i in range(1,len(prova)):
        if prova[i-1] == False and prova[i] == True:
            init.append(i)
        if prova[i-1] == True and prova[i] == False:
            end.append(i)
    
    if prova[-1] == True:
        end.append(len(prova))
            
    avalanches = []

    for s in range(len(init)):
        avalanches.append(new[init[s]:end[s]])

    sizes = []
    durations = []
    for l in range(len(avalanches)):
        sizes.append(np.sum(avalanches[l]))
        durations.append(len(avalanches[l]))
        
    return sizes, durations


def returnbin(n,interv):
    v = []
    if len(n)%interv > 0:
        add = (int(len(n)/interv) + 1)* interv - len(n)
        n = n.tolist()
        for i in range(add):
            n = n + [0]
            
    n = np.asarray(n).reshape(int(len(n)/interv), interv)
    for z in range(len(n)):
        if np.any(n[z]):
            v.append(1)
        else:
            v.append(0)
    return v


def RasterPlot(sample, xtime, av, ax = None, av_color = 'red',
               nsize = 1.5, alpha = 0.3):
    """
    Parameters
    --------
    sample : Array of discretized data. Dimensions : temporal dim x spatial dim1 (x spatial dim2)
    av : width of temporal bin 
    Returns
    --------
    Plots the Raster Plots and the detected avalanches (an avalanche is preceded and followed by white bins)
    """
    if ax == None:
        fig = plt.figure()
        ax = fig.add_subplot(1,1,1)

    s = returnbin(events(sample),av)
    if s[0] == 1:
        start_av = True
    else:
        start_av = False
    s = xtime[(np.where(np.diff(s) != 0)[0]+1)*av]
    if start_av:
        s = np.concatenate([[0], s])
    if s.size % 2 != 0:
        s = np.concatenate([s, [s[-1] + av]])

    for sval in s.reshape(-1, 2):
        ax.axvspan(sval[0], sval[1], 0.01, 0.99, color = av_color, alpha = alpha, zorder = -10)
    for j in range(sample.shape[1]):
        idx = np.where(sample[:,j]> 0)[0]
        ax.plot(xtime[idx], np.ones(len(idx))*j, '|', color = 'black', markersize = nsize)