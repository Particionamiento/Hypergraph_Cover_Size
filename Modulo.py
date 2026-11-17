import numpy as np
import pandas as pd
from IPython.display import display, Markdown, HTML
from gurobipy import * #nlfunc,GRB
import random
import matplotlib.pyplot as plt
from matplotlib import cm
import hypernetx as hnx
import networkx as nx
from itertools import combinations
import itertools
import scipy.sparse as sp
from scipy.sparse import csr_matrix, diags, identity
from k_means_constrained import KMeansConstrained
import time
from igraph  import Graph
from scipy.sparse.linalg import LinearOperator, eigsh
from operator import itemgetter
import math

Instancias = [
"12_20_8_3.txt",
"45_500_2_3.txt", 
"45_500_2_5.txt",
"45_500_5_3.txt",
"45_500_5_5.txt",
"45_500_10_3.txt",
"45_500_10_5.txt",
"90_1000_2_3.txt",
"90_1000_2_5.txt",
"90_1000_5_3.txt",
"90_1000_5_5.txt",
"90_1000_10_3.txt",
"90_1000_10_5.txt",
"150_1500_2_3.txt",
"150_1500_2_5.txt",
"150_1500_5_3.txt",
"150_1500_5_5.txt",
"150_1500_10_3.txt",
"150_1500_10_5.txt",
"180_2000_2_3.txt",
"180_2000_2_5.txt",
"180_2000_5_3.txt",
"180_2000_5_5.txt",
"180_2000_10_3.txt",
"180_2000_10_5.txt"]

def leer_instancia(nombre_archivo, delimitador=" "):
    """
    Lee las dimensiones de la instancia, vector de pesos de los nodos, un vector de costos de hiperaristas y 
    la matriz de incidencia.
    
    Entrada:
        nombre_archivo (str): El nombre del archivo
        delimitador (str): El separador entre elementos (por defecto, espacio).

    Salida:
        tuple: Una tupla con las dimensiones, el vector de pesos, el vector de costos, y la matriz.
    """
    try:
        with open(nombre_archivo, "r") as archivo:
            # Leer las dimensiones de la matriz
            dimensiones = archivo.readline().strip().split(delimitador)
            filas, columnas, d, k = map(int, dimensiones)
            
            # Leer el vector de pesos
            pesos = {i: val for i, val in enumerate(list(map(float, archivo.readline().strip().split(delimitador))))}
            
            # Leer el vector de costos
            costos = {i: val for i,val in enumerate(list(map(float, archivo.readline().strip().split(delimitador))))}

            # Leer la matriz
            matriz = [list(map(float, archivo.readline().strip().split(delimitador))) for _ in range(columnas)]

            return filas, columnas, d, k, pesos, costos, matriz
    except FileNotFoundError:
        print(f"Error: El archivo '{nombre_archivo}' no existe.")
    except ValueError as e:
        print(f"Error al procesar los datos: {e}")
    except Exception as e:
        print(f"Error inesperado: {e}")
    return None

def matriz_NIPS(A,W_he,k):
    """
    Calcula la matriz Laplaciana L = (1/2)(I - Dv^{-1/2} * A * Dv^{-1/2})

    Parámetros:
        A  : np.ndarray, matriz de incidencia (n x m)
        Dv : np.ndarray, vector de grados de los vértices (n, )

    Retorna:
        L : np.ndarray, matriz Laplaciana normalizada (n x n)
    """
    
    # Convertir a arrays de NumPy
    A_ma = csr_matrix(A)                   # Matriz de n*m
    #W_E = [j for i,j in W_he.items()]   # Matriz de m*m
    W_E = np.array([j for i, j in W_he.items()])
    # H * W * H^T
    #product = A.T @ np.diag(W) @ A    # Matriz n*n

    D_v = A_ma.T @ W_E

    # Inversas seguras
    #Dv_inv_sqrt = diags(1.0 / np.sqrt(D_v))
    Dv_inv_sqrt = diags([1.0 / np.sqrt(v1) if v1>0  else 0 for v1 in D_v])
    
    # A = H * W * H^T - Dv
    #H = product - Dv

    n = A_ma.shape[1]

    # De = diag(suma por filas de H) (tamaño de cada hiperarista)
    #De = np.diag(np.sum(A_ma, axis=1))
    De = np.array(A_ma.sum(axis=1)).flatten()  # vector (m,)

    
    #Dv_inv_sqrt = np.diag([1/np.sqrt(x) if x > 0 else 0 for x in np.diag(Dv)])
    De_inv = np.diag([1/x if x > 0 else 0 for x in De])
    
    # Paso 4: Laplaciano Normalizado
    # L = I - Dv^{-1/2} H^T W De^{-1} H Dv^{-1/2}
    I = identity(n)
    W_diag = diags(W_E)
    L = I - Dv_inv_sqrt @ A_ma.T @ W_diag @ De_inv @ A_ma @ Dv_inv_sqrt
    Prod = A_ma.T @ W_diag @ De_inv @ A_ma

    # Paso 5: Eigenvectores (puede devolver valores complejos)
    λₖ, eₖ = eigsh(L,k, which='SM')
    
    return eₖ[:,1:], L, D_v, Prod

def tabla_partición(partition,metodo):

    df_partition = pd.DataFrame({
        'Componente': [f'C{i+1}' for i in range(len(partition))],
        'Número de nodos': [len(component) for component in partition],
        'Nodos': [
            ', '.join(map(str, sorted(component)))
            for component in partition
        ]
    })
    k = len(partition)
    n = sum([len(component) for component in partition])
    # Enunciado
    display(HTML(f"""
    <div style="
        font-family: Georgia, serif;
        font-size: 18px;
        margin-bottom: 15px;
    ">
        El particionamiento de los <b>{n} nodos</b> en
        <b>{k} componentes</b>, obtenido mediante el método
        <b>{metodo}</b>, es:
    </div>
    """))

    pd.set_option('display.max_colwidth', None)

    display(
        df_partition.style
        .set_properties(subset=['Componente', 'Número de nodos'],
                        **{'text-align': 'center'})
        .set_properties(subset=['Nodos'],
                        **{'text-align': 'right'})
        .set_table_styles([
            {'selector': 'th', 'props': [('text-align', 'center')]}
        ])
    )

def Calculo_Omega(Prod,nodos,Dv_1):
    sol = [1 if v in nodos else 0 for v in range(len(Dv_1))]
    M_Dv = np.diag(Dv_1)
    return (sol@(M_Dv-Prod)@sol)/(sol@M_Dv@sol)

def hiper_aristas_en_corte(hiperaristas, componentes):
    """
    Retorna el conjunto de hiperaristas que están en el corte.
    
    Args:
        E: lista de conjuntos, cada conjunto es una hiperarista (conjunto de nodos).
        componentes: lista de conjuntos, cada conjunto es un grupo de nodos en la misma componente.

    Returns:
        corte: lista de índices de hiperaristas que cruzan componentes.
    """
    # Mapeo de nodo a su componente
    nodo_a_comp = {}
    for idx, comp in enumerate(componentes):
        for nodo in comp:
            nodo_a_comp[nodo] = idx

    corte = []
    for i, e in hiperaristas.items():
        componentes_en_e = {nodo_a_comp[nodo] for nodo in e if nodo in nodo_a_comp}
        if len(componentes_en_e) > 1:
            corte.append(i)
    
    return corte

def Modelo_NL2(Prod,Dv,A,k,Ub,Lb,M,Cota_I,flag_mod):
    '''
    Input:
    L: matriz Laplaciana del hipergrafo
    Dv: matriz diagonal de los grados de los vértices
    k: número de particionamiento
    Lb, Ub: Cotas de cada componente
    '''
    #Listas de conjuntos para las variables
    N = range(len(Dv))
    K = range(k)

    #Creación del modelo
    modelo=Model("hipergrafo-particion")
    modelo.Params.timeLimit = 60*60
    #modelo.Params. MIPGap = 0.20
    #modelo.Params.cuts = 0
    #modelo.Params.NodefileStart=0.5
    #modelo.Params.NoRelHeurTime  = 30*60
    modelo.Params.NonConvex = 2
    modelo.setParam("OutputFlag", 0)

    #creación de variables
    x = modelo.addVars(N,K,vtype='B',lb = 0, name='x')

    # Variables continuas auxiliares
    z = modelo.addVars(K, vtype='C',lb = 0, name="z")
    u = modelo.addVars(N, N,K, vtype='C',lb = 0, name="u")
    
    w = modelo.addVars(N, N, K, vtype='B',lb = 0, name="w")

    #z = modelo.addVar(vtype='C', name="z")

    modelo.update()    

    # Restricción: cada nodo pertenece a exactamente una componente
    modelo.addConstrs(quicksum(x[i,c] for c in K) == 1 for i in N) #(2.2)

    # Restricciones de tamaño de cada componente
    modelo.addConstrs(quicksum(x[i,c] for i in N) >= Lb for c in K) #(2.3)
    modelo.addConstrs(quicksum(x[i,c] for i in N) <= Ub for c in K) #(2.3)
    
    
    # Restricciones de covertura
    if flag_mod:
        y = modelo.addVars(M,K,vtype='B',lb = 0, name='y')
        modelo.addConstrs(x[i,k] <= quicksum(A[j][i]*y[j,k] for j in M) for k in K for i in N) #(2.4)
        modelo.addConstrs(quicksum(y[j,k] for k in K) <= 1 for j in M) #(2.5)
        modelo.addConstrs(quicksum(A[j][i]*x[i,k] for i in N) >= sum(A[j])*y[j,k] for j in M for k in K) #(2.6)

    for c in K:
        # Producto punto p^c · q^c = 1 (producto no lineal)
        expr = quicksum(Dv[i]*x[i,c] for i in N)
        modelo.addQConstr(z[c]*expr == 1.0, name=f"norm_{c}")
        


    for i in N:
        for j in N:
            for c in K:
                modelo.addConstr(w[i, j, c] <= x[i, c])
                modelo.addConstr(w[i, j, c] <= x[j, c])
                modelo.addConstr(w[i, j, c] >= x[i, c] + x[j, c] - 1)
                modelo.addConstr(z[c] * w[i, j, c]==u[i, j, c])

    # Función objetivo cuadrática
    Aux = np.diag(Dv)-Prod
    expr = QuadExpr()
    for i in N:
        for j in N:
            for c in K:
                expr += Aux[i,j]*u[i, j, c]
                
    #Cota a la F.O.
    modelo.addConstr(quicksum(Aux[i,j]*u[i, j, c] for i in N for j in N for c in K)>=Cota_I)

    modelo.setObjective(expr, GRB.MINIMIZE)

    modelo.update()
    modelo.optimize()
    
    #modelo.write('modeloNL2.lp')
    
    #Recuperación de variables
    Nodos_S = []
    if modelo.SolCount == 0:
        time_r = modelo.Runtime
        nods = None
        g = None
        return Nodos_S,time_r,nods,g, 0
    else:
        time_r = modelo.Runtime
        nods = modelo.NodeCount
        g = 100*modelo.MIPGap
        for k in K:
            X = []
            for i in N:
                if x[i,k].x != 0:
                    X.append(i)
            Nodos_S.append(X)
        return Nodos_S,time_r,nods,g, modelo.ObjVal

def algoritmo2(S, k, alfa):
    """
    Divide el conjunto S en n partes iguales (o casi iguales).
    Devuelve una lista de subconjuntos.
    """
    S = list(S)  # convertimos a lista para indexar
    
    partes = []
    
    for i in range(k):
        if i < k-1:
            partes.append(set(S[(i)*alfa:(i+1)*alfa]))
        else:
            partes.append(set(S[(i)*alfa:]))
    
    return partes

def Master_model(F,V,k,Peso):
    '''
    Modelo Master para determinar las componentes que pertenecen a la solución tal que 
    se minimice el costo de las hiperaristas utilizadas y formen una partición
    Input:
    V: conjunto de nodos
    k: número de particiones deseadas
    F: conjunto de componentes
    Output:
    modelo
    
    '''
    comp = range(len(F))
    mo = Model()
    
    x = mo.addVars(comp,vtype=GRB.BINARY, name='x')
    
    #Función objetivo
    obj = quicksum(Peso[j]*x[j] for j in comp)
    mo.setObjective(obj, GRB.MINIMIZE)
    
    #Restricción sobre los nodos, uno en cada componente
    mo.addConstrs((quicksum(x[j] for j,nodos in enumerate(F) if i in nodos) == 1 for i in V),name = 'R1')
    
    #Restricción sobre el número de componentes
    mo.addConstr(x.sum() == k,name = 'R2')
    
    mo.update()
    mo.optimize()
    
    mo.write('modelomaster.lp')
    return mo,x

def indices_mayores(lista, n=5):
    indices_ordenados = [i for i, _ in sorted(enumerate(lista), key=itemgetter(1))]
    return indices_ordenados[:n]
    
def Modelo_Fact(Prod,Dv,A,k,Ub,Lb,M,Cota_I,flag_mod):
    '''
    Input:
    L: matriz Laplaciana del hipergrafo
    Dv: matriz diagonal de los grados de los vértices
    k: número de particionamiento
    Lb, Ub: Cotas de cada componente
    '''
    #Listas de conjuntos para las variables
    N = range(len(Dv))
    K = range(k)

    #Creación del modelo
    modelo=Model("hipergrafo-particion-factible")
    modelo.Params.timeLimit = 20
    modelo.setParam("OutputFlag", 0)

    #creación de variables
    x = modelo.addVars(N,K,vtype='B',lb = 0, name='x')

    #z = modelo.addVar(vtype='C', name="z")

    modelo.update()    

    # Restricción: cada nodo pertenece a exactamente una componente
    modelo.addConstrs(quicksum(x[i,c] for c in K) == 1 for i in N) #(2.2)

    # Restricciones de tamaño de cada componente
    modelo.addConstrs(quicksum(x[i,c] for i in N) >= Lb for c in K) #(2.3.1)
    modelo.addConstrs(quicksum(x[i,c] for i in N) <= Ub for c in K) #(2.3.2)
    
    # restricciones de covertura
    if flag_mod:  
        y = modelo.addVars(M,K,vtype='B',lb = 0, name='y')
        modelo.addConstrs(x[i,k] <= quicksum(A[j][i]*y[j,k] for j in M) for k in K for i in N) #(2.4)
        modelo.addConstrs(quicksum(y[j,k] for k in K) <= 1 for j in M) #(2.5)
        modelo.addConstrs(quicksum(A[j][i]*x[i,k] for i in N) >= sum(A[j])*y[j,k] for j in M for k in K) #(2.6)

    modelo.update()
    modelo.optimize()
    
    # Recuperación de variables
    Nodos_S = []
    if modelo.SolCount == 0:
        time_r = modelo.Runtime
        nods = None
        g = None
        return Nodos_S,time_r,nods,g, 0
    else:
        time_r = modelo.Runtime
        nods = modelo.NodeCount
        g = 100*modelo.MIPGap
        for k in K:
            X = []
            for i in N:
                if x[i,k].x != 0:
                    X.append(i)
            Nodos_S.append(X)
        return Nodos_S,time_r,nods,g, modelo.ObjVal
    
def pricing_heu_cov(Lb,Ub,pi,rho,V,E,Dv_1,hiperaristas,k,alpha,Prod,flag):
    '''
    Input:

    Output:

    '''
    cr = [Calculo_Omega(Prod,nodos,Dv_1)-sum([pi[i] for i in nodos]) for e,nodos in hiperaristas.items()]
    #cr = [(W_he[e]-sum(pi[i] for i in nodos)-rho)/sum(W) for e,nodos in hiperaristas.items()]
    ek = sorted(range(len(cr)), key=lambda i: cr[i])  #nuevo orden de indices
    contar = [len(hiperaristas[j]) for j in ek]
    m = len(hiperaristas)
    Sol_g = []  # Para ver cada iteración
    F_aux = []
    cr_aux = []
    peso_aux = []
    pares = {(ek[kj], ek[ki]): hiperaristas[ek[kj]]|hiperaristas[ek[ki]] for kj in range(m) for ki in range(kj+1,m) if len(hiperaristas[ek[kj]]|hiperaristas[ek[ki]]) <= Ub}
    '''
    pares = {}
    for kj in range(m):
        for ki in range(kj+1,m):
            conj = hiperaristas[ek[kj]]|hiperaristas[ek[ki]]
            if len(conj) <= Ub and (Calculo_Omega(Prod,conj,Dv_1) - sum(pi[v] for v in conj) - rho) < 0.01:
                pares[(ek[kj], ek[ki])] = conj
    '''
    #pares_aleatorios = random.sample(list(pares), min(500,len(pares)))
    num_int = min(300,len(pares))
    for edg in list(pares)[:num_int]:
        #print(edg)
        f = pares[edg]
        peso_act = Calculo_Omega(Prod,f,Dv_1)
        costo = peso_act - sum([pi[v] for v in f]) - rho
        cr_min = peso_act
        f_min  = set()
        #i = 2 if edg[1] !=2 else 3
        for i in range(edg[1]+1,m):
            hiper = ek[i]
            union_nod = f|hiperaristas[hiper]
            cr_act = Calculo_Omega(Prod,union_nod,Dv_1)
            if cr_act - sum(pi[v] for v in union_nod) - rho <= 1 and len(union_nod) <= Ub:
                f = union_nod
                peso_act = cr_act 
                actual = sum(pi[v] for v in f)
                Sol_g.append(peso_act - actual - rho)
                if len(f) >= Lb:
                    if peso_act - actual - rho < cr_min:
                        f_min = f #sorted(list(f))
                        cr_min = peso_act - actual - rho
                        peso_min = peso_act
            if min(contar[i:]) == Ub - len(f):
                break
        if all(f_min != conj for conj in F_aux) and len(f_min) > 0:
            #print("nueva columna")
            F_aux.append(f_min)
            cr_aux.append(cr_min)
            peso_aux.append(peso_min)
        if len(F_aux) == alpha:
            break
    #return list(f_min), g_min ,peso_min , cr_min, Sol_g
    alpha = min(alpha,len(F_aux))
    indices = indices_mayores(cr_aux, alpha)
    F_aux = [F_aux[f] for f in indices]
    cr_aux = [cr_aux[f] for f in indices]
    Peso_aux = [peso_aux[f] for f in indices]
    #print('numero de sol encontradas:',len(F_aux),alpha,indices)
    
    return F_aux, Peso_aux , cr_aux

def Seed_location(k,V,eₖ,semilla):
    random.seed(semilla)
    S = []
    primer_nodo = random.choices(V, k=1,)[0]
    S.append(primer_nodo)
    # Selección de los siguientes k-1 nodos basados en la distancia máxima a los seleccionados
    for c in range(1,k):
        farthest_node = max((i for i in V if i not in S), key=lambda i: sum(np.linalg.norm(eₖ[i] - eₖ[s]) for s in S))
        S.append(farthest_node)
    return(S)

def puede_cubrir(H_sel,hiperaristas, S):
    S = set(S)
    union_nodos = set()
    for j in H_sel:
        # determinar si es subconjunto
        if hiperaristas[j] <= S:
            union_nodos |= hiperaristas[j]
            if union_nodos == S:
                return union_nodos == S
    return union_nodos == S

def solucion_inicial(V,m,hiperaristas,k,LB,UB,Dict_nodos):
    #contar = [len(edge) for j,edge in hiperaristas.items()]
    V_c = {v for v in V}
    Componente = [set() for i in range(k)]
    H_sel = [e for e in range(m)]
    for i in range(k-1): 
        random.shuffle(H_sel)
        for j in H_sel:
            Aux = Componente[i] | hiperaristas[j]
            if len(Aux) <= UB and puede_cubrir(H_sel,hiperaristas, V_c-hiperaristas[j]):
                Componente[i] = Aux
                V_c = V_c - hiperaristas[j]
                if len(Aux) >= LB:
                    edge_use = set(sum((Dict_nodos[v] for v in Componente[i]),[]))
                    H_sel = list(set(H_sel) - edge_use)
                    break
    if len(V_c) >= LB and len(V_c) <= UB:
        Componente[k-1] = V_c
    if len(Componente) == k:
        return Componente
    else:
        print("Error en la solución inicial",len(Componente))

def pricing_heu_denso(Lb,Ub,pi,rho,V,E,Dv_1,hiperaristas,k,alpha,Prod,flag):
    '''
    Eliminar SC
    Input:
    - Lb, Ub:cota inferior y superior, respectivamente, para el tamaño de cada componente. 
    - pi, rho: precios sombra.

    Output:
    

    '''
    cr = [Calculo_Omega(Prod,nodos,Dv_1)-sum([pi[i] for i in nodos]) for e,nodos in hiperaristas.items()]
    #cr = [(W_he[e]-sum(pi[i] for i in nodos)-rho)/sum(W) for e,nodos in hiperaristas.items()]
    ek = sorted(range(len(cr)), key=lambda i: cr[i])
    contar = [len(hiperaristas[j]) for j in ek]
    m = len(hiperaristas)
    Sol_g = []  # Para ver cada iteración
    F_aux = []
    cr_aux = []
    promedio = int(len(V)/k)
    peso_aux = []
    pares = {(ek[kj], ek[ki]): hiperaristas[ek[kj]]|hiperaristas[ek[ki]] for kj in range(m) for ki in range(kj+1,m) if len(hiperaristas[ek[kj]]|hiperaristas[ek[ki]]) <= Ub}
    num_int = min(200,len(pares))
    for edg in list(pares)[:num_int]:
        f = pares[edg]
        #print('++++++++++++++++++++++++++Par de nodos',edg, len(f), 'nodos:', f)
        peso_act = Calculo_Omega(Prod,f,Dv_1)
        costo = peso_act - sum([pi[v] for v in f]) - rho
        cr_min = peso_act
        f_min  = set()
        #i = 2 if edg[1] !=2 else 3
        for i in range(m):
            hiper = ek[i]
            #print('nodos de la hiperarista ',i,' :', hiperaristas[hiper])
            union_nod = f|hiperaristas[hiper]
            cr_act = Calculo_Omega(Prod,union_nod,Dv_1)
            #print('Costo reducido:', cr_act - sum(pi[v] for v in union_nod) - rho)
            if cr_act - sum(pi[v] for v in union_nod) - rho <= 0 and len(union_nod) <= Ub:
                f = union_nod
                peso_act = cr_act 
                actual = sum(pi[v] for v in f)
                Sol_g.append(peso_act - actual - rho)
                if len(f) >= Lb and peso_act - actual - rho < cr_min:
                    #print('solución factible:',f)
                    f_min = f #sorted(list(f))
                    cr_min = peso_act - actual - rho
                    peso_min = peso_act
            #if min(contar[i:]) >= Ub - len(f) and flag:
            if Ub - len(f) <= promedio:
                #print('Termina porque las hiperaristas son grandes',min(contar[i:]),Ub,len(f))
                break
            if min(contar[i:]) == Ub - len(f):
                print('termina porque alcanzo la cota superior')
                break
            i += 1
        # Busqueda Local
        change = True
        
        if len(f_min)>0:
            #print('solución cubierta',len(f_min))
            # Quitar nodos
            for i in f_min:
                #print('nodo ha quitar:',i)
                E = f_min - {i}
                omega_act = Calculo_Omega(Prod,E,Dv_1)
                cr_act = omega_act - sum(pi[v] for v in E) - rho
                #print('Costo reducido al eliminar',cr_act,'vs',cr_min)
                if len(E) >= Lb and cr_act < cr_min:
                    #print('se quito el nodo:',i)
                    f_min = E
                    cr_min = cr_act
                    peso_min = omega_act
                if len(f_min) == Lb:
                    break
        if all(f_min != conj for conj in F_aux) and len(f_min) > 0:
            F_aux.append(f_min)
            cr_aux.append(cr_min)
            peso_aux.append(peso_min)
            
        
        
    #return list(f_min), g_min ,peso_min , cr_min, Sol_g
    alpha = min(alpha,len(F_aux))
    indices = indices_mayores(cr_aux, alpha)
    F_aux = [F_aux[f] for f in indices]
    cr_aux = [cr_aux[f] for f in indices]
    Peso_aux = [peso_aux[f] for f in indices]
    
    return F_aux, Peso_aux , cr_aux

def generar_particion_CG_covertura(
    F1,
    V,
    k,
    Prod,
    Dv_1,
    E,
    hiperaristas,
    Lb,
    Ub,
    alps,
    eₖ,
    iteraciones=75,
):
    """
    Genera una partición mediante generación de columnas (Column Generation).

    Parámetros
    ----------
    F1 : list
        Componentes iniciales candidatas.
    V : iterable
        Conjunto de nodos.
    k : int
        Número de componentes de la partición.
    Prod : objeto
        Datos de productos para calcular los pesos.
    Dv_1 : objeto
        Parámetro utilizado por Calculo_Omega.
    E : iterable
        Conjunto de elementos o relaciones del problema.
    hiperaristas : iterable
        Hiperaristas del hipergrafo.
    Lb, Ub : int o float
        Límites utilizados en el problema de pricing.
    alps : float
        Parámetro alpha del problema de pricing.
    e_k : objeto
        Datos utilizados para agrupar los nodos mediante KMeans.
    iteraciones : int, opcional
        Número máximo de iteraciones. Por defecto, 75.
        
    Retorna
    -------
    Componente_final : list
        Lista de componentes seleccionadas en la solución final.
    """

    start_h = time.time()
    n = len(V)
    Peso1 = [Calculo_Omega(Prod,nodos,Dv_1) for i,nodos in enumerate(F1)]
    # creación del problema maestro
    mo,x = Master_model(F1,V,k,Peso1)
    # k-means
    alpha = alps
    Max_iter    = iteraciones  # Número de iteraciones para CG
    RelObj      = []   # Evolución de la funcion objetivo relajada
    Precios_S   = []   # Evolucion del precios sombra
    Factibles   = 0    # Soluciónes infactibles
    hiper_corte = []   # Hiperaristas en el corte
    for it in range(Max_iter):
        end_h = time.time()
        iteration_time = end_h - start_h
        if iteration_time >=30*60:
            break
        #print('**************************** It: ', it, ' **********************\n')
        '''                                 Linear Relaxation                                 '''
        re = mo.relax()
        # Solver parameters
        re.Params.OutputFlag     = False;   re.Params.TimeLimit     = 2*60
        re.Params.FeasibilityTol = 1e-8;    re.Params.OptimalityTol = 1e-8  
        re.Params.ScaleFlag = 0
        re.optimize()
        Componente_re = [F1[int(v.VarName[2:-1])] for v in re.getVars() if v.X ==1]
        hiper_corte.append(len(hiper_aristas_en_corte(hiperaristas, Componente_re)))

        RelObj.append(re.ObjVal)

        CG_Dict_pi = {i :re.getConstrByName("R1["+str(i)+']').Pi for i in V}
        CG_Dict_rho = re.getConstrByName("R2").Pi

        Precios_S.append([CG_Dict_pi,CG_Dict_rho])

        l = len(F1)
        s = 0
        # Optimización de modelo pricing
        start3 = time.time()
        cost_red = 0
        Sol_nodos,peso_comp,val = pricing_heu_cov(Lb,Ub,CG_Dict_pi,CG_Dict_rho,V,E,Dv_1,hiperaristas,k,alpha,Prod,True)
        if len(val) > 0 :
            val1 = []
            val2 = []
            for a1,cost_red in enumerate(val):
                if cost_red < 0.01:
                    F1.append(Sol_nodos[a1])
                    Peso1.append(peso_comp[a1])
                    s += 1
        end3 = time.time()
        num_sol = len(val)

        #Crear componentes complementarias para el componente creado 
        if s >= 1:
            agre = 0
            start2 = time.time()
            col_agr = range(s)
            for j in col_agr:
                #print('complemento a la solución',j)
                Vp = [i for i in V if i not in F1[l+j]]                              
                # Nodos restantes
                eF = [eₖ[v] for v in Vp]
                num = 20
                for intento in range(num):
                    n_sol = 10*(intento+1)
                    tolerancia = (1e-8)*5**(intento+1)
                    km = KMeansConstrained(n_clusters = k-1, size_min = Lb, size_max = (n-len(F1[l+j])) - (k-2)*Lb,
                                           n_init=n_sol, tol = tolerancia, verbose=0).fit_predict(eF)
                    sol_nodos = [{Vp[i] for i in range(len(km)) if km[i]==c} for c in range(k-1)]
                    peso_comp = [Calculo_Omega(Prod,comp,Dv_1) for comp in sol_nodos]
                    # Verificar cubrimiento
                    if all(puede_cubrir(E,hiperaristas, comp) for comp in sol_nodos):
                        s += k-1
                        F1 += sol_nodos
                        Peso1 += peso_comp
                        #print('Soluciones espectrales agregadas',s)
                        Factibles +=1
                        #print('ingreso solución')
                        agre += 1
                        break
                    if intento == num - 1:
                        #print(f"Partición válida NO encontrada en el intento {intento+1}")
                        for componente_compl in sol_nodos:
                            #Agregar subconjunto de nodos con cubrimiento
                            if puede_cubrir(E,hiperaristas, componente_compl):
                                s += k-1
                                F1 += sol_nodos
                                Peso1 += peso_comp

            end2 = time.time()

            # Agregar nuevas variables 
            x.update(mo.addVars(range(l,l+s), vtype = 'B', name='x', obj = Peso1[l:l+s]))
            mo.update()

            # Actualización del modelo
            sense, rhs = '=', 1.0

            # Agregar las nuevas componentes a las restricciones
            Columnas = {v: [] for v in V}
            for j in range(l,l+s):
                 for i in F1[j]:
                        Columnas[i].append(j)

            for v,col in Columnas.items():
                nom  = "R1["+str(v)+"]"               
                co   = mo.getConstrByName(nom)
                lhs  = mo.getRow(co)                      
                mo.remove(co)                            
                lhs += quicksum(x[i] for i in col)                               
                mo.addLConstr(lhs, sense, rhs, nom) 

            # Actualizar conjunto de componentes
            co   = mo.getConstrByName('R2')
            lhs  = mo.getRow(co)
            mo.remove(co)                                  
            lhs += quicksum(x[i] for i in range(l,l+s))    
            mo.addLConstr(lhs, sense, k, 'R2')
            mo.update()
            #mo.write('mo_actualizado.lp')
            end_h = time.time() 
            if end_h-start_h >= 30*60:
                break
        else:
            print('Termina el algoritmo con costo reducido',cost_red,'despues de ',it,'iteraciones')
            break 
    end_h = time.time() 
    print(end_h-start_h)
    mo.optimize()
    Componente_final = [F1[num] for num,val in x.items() if val.x ==1]
    #corte_CG = hiper_aristas_en_corte(hiperaristas, Componente_final[-1])
    end_CG = time.time()
    print('------------------------------Z:',mo.ObjVal,'Parametros:',alps,it,end_h-start_h)       
    return Componente_final

def generar_particion_CG_denso(
    F1,
    V,
    k,
    Prod,
    Dv_1,
    E,
    hiperaristas,
    Lb,
    Ub,
    alps,
    eₖ,
    iteraciones=75,
):
    """
    Genera varias k-particiones densas con restricciones de tamaño mediante generación de columnas (Column Generation).

    Parámetros
    ----------
    F1 : list
        Componentes iniciales candidatas.
    V : iterable
        Conjunto de nodos.
    k : int
        Número de componentes de la partición.
    Prod : objeto
        Datos de productos para calcular los pesos.
    Dv_1 : objeto
        Parámetro utilizado por Calculo_Omega.
    E : iterable
        Conjunto de elementos o relaciones del problema.
    hiperaristas : iterable
        Hiperaristas del hipergrafo.
    Lb, Ub : int o float
        Límites utilizados en el problema de pricing.
    alps : float
        Parámetro alpha del problema de pricing.
    e_k : objeto
        Datos utilizados para agrupar los nodos mediante KMeans.
    iteraciones : int, opcional
        Número máximo de iteraciones. Por defecto, 75.
        
    Retorna
    -------
    Componente_final : list
        Lista de componentes seleccionadas en la solución final.
    """

    #CG
    start_h = time.time()
    n = len(V)
    Peso1 = [Calculo_Omega(Prod,nodos,Dv_1) for nodos in F1]
    # creación del problema maestro
    mo,x = Master_model(F1,V,k,Peso1)
    # k-means
    alpha = alps
    Max_iter    = iteraciones  # Número de iteraciones para CG
    RelObj      = []           # Evolución de la funcion objetivo relajada
    Precios_S   = []           # Evolucion del precios sombra
    Factibles   = 0            # Soluciónes infactibles
    hiper_corte = []           # Hiperaristas en el corte
    for it in range(Max_iter):
        end_h = time.time()
        iteration_time = end_h - start_h
        if iteration_time >=30*60:
            break
        #print('**************************** It: ', it, ' **********************\n')
        '''                                 Linear Relaxation                                 '''
        re = mo.relax()
        # Solver parameters
        re.Params.OutputFlag     = False;   re.Params.TimeLimit     = 2*60
        re.Params.FeasibilityTol = 1e-8;    re.Params.OptimalityTol = 1e-8  
        re.Params.ScaleFlag = 0
        re.optimize()
        Componente_re = [F1[int(v.VarName[2:-1])] for v in re.getVars() if v.X ==1]
        hiper_corte.append(len(hiper_aristas_en_corte(hiperaristas, Componente_re)))

        RelObj.append(re.ObjVal)

        CG_Dict_pi = {i :re.getConstrByName("R1["+str(i)+']').Pi for i in V}
        CG_Dict_rho = re.getConstrByName("R2").Pi

        Precios_S.append([CG_Dict_pi,CG_Dict_rho])

        l = len(F1)
        s = 0
        # Optimización de modelo pricing
        start3 = time.time()
        cost_red = 0
        Sol_nodos,peso_comp,val = pricing_heu_cov(Lb,Ub,CG_Dict_pi,CG_Dict_rho,V,E,Dv_1,hiperaristas,k,alpha,Prod,False)
        if len(val) > 0 :
            val1 = []
            val2 = []
            for a1,cost_red in enumerate(val):
                if cost_red < 0.01:
                    F1.append(Sol_nodos[a1])
                    Peso1.append(peso_comp[a1])
                    s += 1
        end3 = time.time()
        num_sol = len(val)

        #Crear componentes complementarias para el componente creado 
        if s >= 1:
            agre = 0
            start2 = time.time()
            col_agr = range(s)
            for j in col_agr:
                Vp = [i for i in V if i not in F1[l+j]]                              
                # Nodos restantes
                n_CG = len(Vp)
                eF = [eₖ[v] for v in Vp]
                num = 20
                km = KMeansConstrained(n_clusters = k-1, size_min = Lb, size_max = (n-len(F1[l+j])) - (k-2)*Lb,
                           random_state=0, n_init=20, tol = 1e-8, verbose = 0).fit_predict(eF)
                sol_nodos = [{Vp[i] for i in range(len(km)) if km[i]==c} for c in range(k-1)]
                peso_comp = [Calculo_Omega(Prod,comp,Dv_1) for comp in sol_nodos]
                #Agregar soluciones
                s += k-1
                F1 += sol_nodos
                Peso1 += peso_comp
                #print('Soluciones espectrales agregadas',s)
                Factibles +=1
            end2 = time.time()

            # Agregar nuevas variables 
            x.update(mo.addVars(range(l,l+s), vtype = 'B', name='x', obj = Peso1[l:l+s]))
            mo.update()

            # Actualización del modelo
            sense, rhs = '=', 1.0

            # Agregar las nuevas componentes a las restricciones
            Columnas = {v: [] for v in V}
            for j in range(l,l+s):
                 for i in F1[j]:
                        Columnas[i].append(j)

            for v,col in Columnas.items():
                nom  = "R1["+str(v)+"]"               
                co   = mo.getConstrByName(nom)
                lhs  = mo.getRow(co)                      
                mo.remove(co)                            
                lhs += quicksum(x[i] for i in col)                               
                mo.addLConstr(lhs, sense, rhs, nom) 

            # Actualizar conjunto de componentes
            co   = mo.getConstrByName('R2')
            lhs  = mo.getRow(co)
            mo.remove(co)                                  
            lhs += quicksum(x[i] for i in range(l,l+s))    
            mo.addLConstr(lhs, sense, k, 'R2')
            mo.update()
            #mo.write('mo_actualizado.lp')
            end_h = time.time() 
            if end_h-start_h >= 30*60:
                break
        else:
            print('Termina el algoritmo con costo reducido',cost_red,'despues de ',it,'iteraciones')
            break  
    end_h = time.time() 
    print(end_h-start_h)
    mo.optimize()
    Componente_final = [F1[num] for num,val in x.items() if val.x ==1]
    end_CG = time.time()
    print('------------------------------Z:',mo.ObjVal,'Parametros:',alps,it,end_h-start_h)       
    return Componente_final
