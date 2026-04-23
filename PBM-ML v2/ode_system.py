import numpy as np
import scipy.special

def ode_sys(t, N, *parameters):

    N = N.ravel()

    N = np.maximum(0, N)

    # no  negative constraints
    # Unpack the parameters
    # x, y, alpha_max , e, m , V_L, v, L, Rotation_speed = parameters
    alpha_max , e, m , V_L, v, L, Rotation_speed = parameters

    L_p = 2E-9
    D_f = 2
    d = 52 # mm
    D = 25 * 1E-3
    h_1 = 10 * 1E-3
    rho_c = 1000 # kg/m^3
    dyn_viscosity = 0.8891 # mPa.s
    kinematic_viscosity = 8.917E-7 # m^2/s

    kronecker_delta = np.eye(m, dtype=int)

    L_c = np.ones(m)
    L_c = np.power((L/L_p),2/D_f)*L_p

    alpha = np.ones((m, m))

    i = np.arange(m)
    j = np.arange(m)
    i, j = np.meshgrid(i, j, indexing="ij")

    # alpha[i,j] = ((np.exp(-x*(1-(i+1)/(j+1))**2))/(((i+1)*(j+1))**y))* alpha_max

    # another option for alpha 
    mask = i >= j

    alpha[mask] = alpha_max * np.power(((L[i[mask]]/L[j[mask]])/(1+(L[i[mask]]/L[j[mask]]))),2)
    alpha[~mask] = alpha.T[~mask]

    Re = rho_c * (Rotation_speed * d* 1E-3 /60) * d / dyn_viscosity

    Ne = 75*Re**(-1) + 25*Re**(-0.6) + 1.5*Re**(-0.2)

    epsilon = Ne * ((Rotation_speed* 2 * np.pi * d* 1E-3 /60)**(3)) * ((d*1E-3)**4) * ((V_L*1E-6)**(-2/3)) # W/kg

    G = np.sqrt(epsilon/(kinematic_viscosity))

    beta = G/6 *np.power((L_c[i]+L_c[j]),3)

    g = np.dot(alpha,beta)

    eta = np.zeros((m,m,m))

    j = np.arange(m)
    k = np.arange(m)
    j, k = np.meshgrid(j, k, indexing="ij")

    for i in np.arange(m):
        if i == 0:
            # eta[j,k,i] = 0
            mask1 = np.logical_and(v[j] + v[k] >= v[i], v[j] + v[k] <= v[i+1])
            eta[j[mask1],k[mask1],i] = (v[i+1] - v[j[mask1]] - v[k[mask1]])/(v[i+1] - v[i])
        elif i == m-1:
            # mask2 = v[j] + v[k] >= v[i]
            # eta[j[mask2],k[mask2],i] = (v[j[mask2]] + v[k[mask2]])/v[m-1]
            mask3 = np.logical_and(v[j] + v[k] <= v[i], v[j] + v[k] >= v[i-1])
            eta[j[mask3],k[mask3],i] = (v[j[mask3]] + v[k[mask3]] - v[i-1])/(v[i] - v[i-1])
        else:
            mask1 = np.logical_and(v[j] + v[k] >= v[i], v[j] + v[k] <= v[i+1])
            eta[j[mask1],k[mask1],i] = (v[i+1] - v[j[mask1]] - v[k[mask1]])/(v[i+1] - v[i])
            mask3 = np.logical_and(v[j] + v[k] <= v[i], v[j] + v[k] >= v[i-1])
            eta[j[mask3],k[mask3],i] = (v[j[mask3]] + v[k[mask3]] - v[i-1])/(v[i] - v[i-1])

    np.set_printoptions(precision=2, suppress=True)
                
    s = np.zeros(m)
    s = e * L_c
    gamma_mod = np.zeros((m,m), dtype=np.float64)
    gamma_mod_mod = np.zeros((m,m), dtype=np.float64)

    i = np.arange(m)
    j = np.arange(m)
    j, i = np.meshgrid(j, i, indexing="ij")

    gamma_unmod = np.zeros((m, m))
    mask = j >= i
    gamma_unmod[mask] = scipy.special.comb(j[mask] + 1, i[mask] + 1) / np.sum(scipy.special.comb(j[mask] + 1, i[mask] + 1), axis=0) 
    gamma_mod[j,i] = (gamma_unmod[j,i]*v[i])/(np.sum(gamma_unmod[j,i] * v[j],axis=0))

    # # best as of now - 9th of july
    # for j_it in np.arange(m):
    #     for i_it in np.arange(m):
    #         denum = 0
    #         for k_it in np.arange(i_it, j_it + 1):
    #             denum += scipy.special.comb(k_it + 1, i_it + 1) * v[k_it]
    #         if denum != 0:
    #             gamma_mod[j_it, i_it] = scipy.special.comb(j_it + 1, i_it + 1) * v[i_it] / denum
    
    # gamma_mod_mod[j,i]  = gamma_mod[j,i] / np.sum(gamma_mod[j,i],axis=0)

    dNdt_list = np.zeros(m)
    agglomeration_B = np.zeros(m)
    agglomeration_D = np.zeros(m)
    Breakage_B = np.zeros(m)
    Breakage_D = np.zeros(m)

    j = np.arange(m)
    k = np.arange(m)
    j, k = np.meshgrid(j, k, indexing="ij")
    mask1 = j >= k
    # agglomeration birth
    for i in np.arange(m):
        
        if i == 0:
            mask3 = np.logical_and(v[j] + v[k] <= v[1], i == 0)
            mask_begin = np.logical_and(mask1, mask3)
            agglomeration_B[i] = np.sum(
            (1 - 0.5 * kronecker_delta[j[mask_begin], k[mask_begin]])
            * eta[j[mask_begin], k[mask_begin], i]
            * g[j[mask_begin], k[mask_begin]]
            * N[j[mask_begin]]
            * N[k[mask_begin]]
            )

        elif i == m - 1:
            mask4 = np.logical_and(v[j] + v[k] >= v[m - 2], i == m - 1)
            mask_end = np.logical_and(mask1, mask4)
            agglomeration_B[i] = np.sum(
            (1 - 0.5 * kronecker_delta[j[mask_end], k[mask_end]])
            * eta[j[mask_end], k[mask_end], i]
            * g[j[mask_end], k[mask_end]]
            * N[j[mask_end]]
            * N[k[mask_end]]
            )

        else:
            mask21 = np.logical_and(i >= 1, v[np.maximum(i - 1, 0)] <= v[j] + v[k])
            mask22 = np.logical_and(i < m - 1, v[j] + v[k] <= v[np.minimum(i + 1, m - 1)])
            mask_middle1 = np.logical_and(mask1, mask21)
            mask_middle = np.logical_and(mask_middle1, mask22)
            agglomeration_B[i] = np.sum(
            (1 - 0.5 * kronecker_delta[j[mask_middle], k[mask_middle]])
            * eta[j[mask_middle], k[mask_middle], i]
            * g[j[mask_middle], k[mask_middle]]
            * N[j[mask_middle]]
            * N[k[mask_middle]]
            )

    agglomeration_B = agglomeration_B

    # agglomeration death

    i = np.arange(m)
    k = np.arange(m)
    i, k = np.meshgrid(i, k, indexing="ij")

    agglomeration_D = np.sum(g[i,k]*N[k], axis=1)*N

    # Breakage birth

    # for i in np.arange(m):
    #     for k in np.arange(m):
    #         Breakage_B[i] += gamma_mod[k,i] * s[k] * N[k]

    Breakage_B = np.sum(gamma_mod[k,i] * s[k] * N[k], axis=0)

    # Breakage death
    Breakage_D = s * N

    dNdt_list = agglomeration_B - agglomeration_D + Breakage_B - Breakage_D

    return dNdt_list
