# Reprodutibilidade dos resultados da tese

Esta pasta guarda a referência ("golden files") dos resultados da tese e o ambiente que permite reavaliá-los.

## Commits de cada caso

| Caso | Commit | Branch | Resultados salvos |
|---|---|---|---|
| Caso 1 (uma aeronave, 10 aeroportos) | a0c97fd | `main` | `Database/Results/Optimization/optim_*.txt` (anteriores à tese; não batem com o ótimo publicado) |
| Caso 2 DD (família, mono-objetivo) | c6335c2 | `mono_obj_DD_profit_family` | só as frequências da última avaliação |
| Caso 3 DD lucro × CO2 | 074f5fe | `multi_obj_DD_profit_CO2` | os 4 Paretos em `Database/Results_Multi_Optim/` |
| Caso 3 GCD lucro × CO2 | bfe93b6 | `multi_obj_GCD_profit_CO2` | os Paretos estão no commit 074f5fe |

A branch `dev_alejandro` é posterior à tese e não deriva dessas branches.

## Ambiente

`environment_py38_lock.yml`: Python 3.8, numpy 1.19, scipy 1.5, scikit-learn 0.24.2 (versão exigida pelas RNAs `.joblib` do PW120), pandas 1.1, pymoo 0.5.0 (as branches de caso usam `pymoo.core`), numba 0.53, glpk e coin-or-cbc.

```
micromamba create -n mdo -f reproducibility/environment_py38_lock.yml
```

## Como reavaliar um ponto do Caso 3

1. `git checkout 074f5fe` (DD) ou `bfe93b6` (GCD).
2. No GCD, troque os índices fixos 57, 3 e 64 em `Optimization/aircraft_family_multiobjective.py` (linhas 104 a 111) por `x[0]`, `x[1]` e `x[2]`.
3. No Linux ou Mac, renomeie os arquivos `.pkL` para `.pkl` (esta branch já faz isso).
4. A partir de `framework/`, com o `cbc` no PATH:
   `python ../reproducibility/golden_eval.py '[[57,4,60]]'`

## Resultado da Fase 0

| Caso | Indivíduo | Lucro salvo | Reproduzido | Dif. | CO2 salvo | Reproduzido | Dif. |
|---|---|---|---|---|---|---|---|
| 3 GCD | 57, 4, 60 | 2.313.183 | 2.309.246 | −0,17% | 0,000377 | 0,000362 | −4,1% |
| 3 GCD | 48, 13, 60 | 2.306.270 | 2.296.558 | −0,42% | 0,000395 | 0,000378 | −4,3% |
| 3 DD | 18, 28, 53 | 2.142.002 | 2.111.823 | −1,41% | 0,0004526 | 0,0004587 | +1,35% |

**Atenção:** o MILP da rede (`Network/family_network_optimization.py`) roda com `timeLimit` de 300 a 360 s e devolve a melhor solução encontrada até ali, não o ótimo provado. Por isso os valores mudam com a máquina e com a versão do solver.
