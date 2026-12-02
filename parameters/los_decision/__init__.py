"""Equivalente a parameters.losDecision (Vienna 5G SL Simulator).

Classes que decidem o estado LOS/NLOS de cada enlace. Todas implementam
get_los(nLinks, nUser, nAntenna, nSegment, blockageMap, distance, userHeight)
e retornam um array lógico [nUser x nAntenna x nSegment].

Convenção de ordenação dos enlaces: vetores [1 x nLinks] são remodelados para
[nUser, nAntenna, nSegment] em ordem coluna (Fortran), como no reshape do MATLAB.
"""
