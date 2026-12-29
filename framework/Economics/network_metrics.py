"""Métricas da rede calculadas a partir das tabelas por arco (kpi_df2)."""
import numpy as np

NM_TO_KM = 1.852
CO2_PER_KG_FUEL = 3.15  # kg de CO2 por kg de querosene (ICAO)


def revenue_passenger_km(kpi_dfs):
    """Passageiros-km transportados: soma de demanda × distância nos arcos atendidos.

    kpi_dfs: tabelas por arco das aeronaves da família, todas na mesma ordem de
    arcos, com as colunas 'aircraft_number', 'demand' e 'distances' (nm).
    """
    served = np.zeros(len(kpi_dfs[0]), dtype=bool)
    for df in kpi_dfs:
        served |= df["aircraft_number"].to_numpy() > 0
    ref = kpi_dfs[0]
    return float(np.sum(ref["demand"].to_numpy() * ref["distances"].to_numpy() * NM_TO_KM * served))


def co2_per_passenger_km(total_fuel_kg, kpi_dfs):
    """kg de CO2 por passageiro-km (B-43)."""
    rpk = revenue_passenger_km(kpi_dfs)
    return CO2_PER_KG_FUEL * total_fuel_kg / rpk if rpk > 0 else float("inf")


def arc_order(airport_keys, computation_mode):
    """Rótulos 'ORIGEM_DESTINO' dos arcos na ordem das variáveis do MILP:
    no modo 0, primeiro todos os pares i < j e depois i > j; nos outros
    modos, linha a linha (i, depois j), sem a diagonal."""
    n = len(airport_keys)
    if computation_mode == 0:
        pairs = [(i, j) for i in range(n) for j in range(n) if i < j] + \
                [(i, j) for i in range(n) for j in range(n) if i > j]
    else:
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    return ['{}_{}'.format(airport_keys[i], airport_keys[j]) for i, j in pairs]


def align_to_arcs(route_df, airport_keys, computation_mode):
    """B-69: põe a tabela por rota (índice 'ORIGEM_DESTINO', vinda de
    flatten_dict, em ordem de linha) na ordem dos arcos de kpi_df2. Antes,
    as duas eram concatenadas por posição, e o número de voos de uma rota
    multiplicava o combustível de outra."""
    return route_df.loc[arc_order(airport_keys, computation_mode)].reset_index(drop=True)
