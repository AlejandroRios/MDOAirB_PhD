# Testes (Fase 1)

Testes de física e da rede comparados com implementações de referência independentes (`reference.py`: ISA, escoamento compressível, Sutherland e fator de aceleração calculado numericamente).

```
python -m pytest tests
```

Ambiente: `reproducibility/environment_py38_lock.yml` (precisa do `glpk` no PATH).

Os testes marcados com `xfail` documentam bugs conhecidos, com o código do bug na razão (ver o relatório de avaliação). O `xfail_strict = true` faz o teste falhar quando o bug for corrigido, para lembrar de tirar a marcação.

| Arquivo | O que verifica | Bugs documentados |
|---|---|---|
| `test_atmosphere.py` | T, p e ρ da ISA; desvio de ISA; velocidade do som; viscosidade | B-31 |
| `test_airspeed.py` | CAS ↔ TAS ↔ Mach, ida e volta, altitude de crossover | — |
| `test_acceleration_factor.py` | fator de aceleração em CAS e Mach constantes; escolha do fator na subida | B-03, B-37 |
| `test_network.py` | MILP em instâncias de 3 e 4 aeroportos com solução conhecida; erro explícito quando a rede é inviável | B-01, B-38 |
| `test_engine.py` | turbofan: TSFC de cruzeiro de 11 motores reais, bocal, balanço do eixo, vazão no fan, ciclo inviável, marcha lenta; CG com dois motores | — |
| `test_mission.py` | Breguet analítico; subida até a altitude-alvo; cruzeiro aditivo na distância; missão FRA–CDG completa | B-04, B-05, B-24, B-39 |
| `test_noise.py` | jato contra o exemplo resolvido da NASA; bandas e tons; ruído aerodinâmico; PNL, EPNL e correção de tom; limites dos Capítulos 4 e 14; resposta ao projeto; turboélice | B-30, B-53, B-72, B-73 |
