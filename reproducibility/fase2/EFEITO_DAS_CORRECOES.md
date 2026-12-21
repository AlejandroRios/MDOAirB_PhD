# Fase 2: efeito das correções P1

Ponto de referência: indivíduo 57-4-60, o de maior lucro no Pareto salvo do Caso 3 GCD (lucro × CO2). Os dados de geometria e pesos de cada aeronave são os do banco da tese em todas as linhas, para isolar o efeito de cada correção.

## 1. Rede (B-01)

| Versão | Lucro diário (US$) | Métrica de CO2 da tese | Tempo do MILP |
|---|---|---|---|
| Pareto salvo da tese | 2.313.183 | 0,000377 | — |
| Formulação antiga, código atual (A) | 2.299.980 | 0,000353 | 301 s (parou no limite de tempo) |
| Formulação corrigida (E0) | **709.522** | 0,000165 | 1 s (ótimo provado) |

Na formulação antiga, a conservação de fluxo de uma só mercadoria deixava o MILP levar os passageiros por arcos mais baratos, para destinos que não eram os deles. A receita continuava sendo contada pela demanda total, mas o custo caía. Com cada par origem-destino atendido no próprio arco, **o lucro do melhor ponto cai 69%**. Seis pares (MAD–HEL, BCN–DME, DUB–IST, nos dois sentidos) ficam fora do alcance das três aeronaves e deixam de ser atendidos, o que soma 346 passageiros de 35.490.

Como o problema fica separável por arco, o solver passa a provar o ótimo em cerca de 1 s. Isso também resolve o B-36 (parada pelo limite de tempo).

**Consequência para a tese:** os lucros absolutos dos Casos 2 e 3, e provavelmente a forma das frentes de Pareto, mudam. A comparação DD × GCD precisa ser refeita.

## 2. Missão (B-03, B-37, B-04, B-39)

Amostra: 8 rotas por aeronave, espalhadas em distância (24 missões). O desvio é em relação aos valores gravados no banco da tese.

| Versão do código | Missões que falham | Combustível (média; faixa) | DOC (média; faixa) |
|---|---|---|---|
| B: `dev_alejandro` sem correções | 10 de 24 | −0,8% (−4,9 a +4,6) | −1,0% (−3,8 a +2,1) |
| C: + B-03 e B-37 (fator de aceleração) | 8 de 24 | −0,4% (−4,5 a +2,3) | −0,9% (−3,6 a +0,8) |
| D: + B-04 e B-39 (início e fim da subida) | **1 de 24** | +2,1% (−1,7 a +9,9) | +0,2% (−2,6 a +2,8) |

Efeito de cada passo, nas rotas que rodam nas duas versões:
- **B-03 e B-37:** combustível +0,5% em média (−3,6 a +2,4).
- **B-04 e B-39:** combustível +3,0% em média (+0,9 a +10,7) e DOC +1,1%. A subida passa a começar sempre a 1.500 ft acima do aeroporto e termina exatamente no nível de cruzeiro.

**Achado importante:** em `dev_alejandro`, 10 das 24 missões falham dentro do integrador (`ts must be strictly increasing`, `index 0 is out of bounds`). Numa avaliação do otimizador, essas rotas recebem DOC "infinito" e deixam de ser atendidas. A correção do evento de parada (B-39) elimina quase todas as falhas. A que resta (LHR–MAD na aeronave pequena) é um erro de sinal no `brentq` e fica para a próxima etapa.

## 3. O que falta

- **Efeito combinado de ponta a ponta:** recalcular as 562 missões das 3 aeronaves com o código corrigido e rodar a rede. Isso leva cerca de 1 h de CPU por versão.
- **Reotimizar o Caso 3** com tudo corrigido. Antes disso, é preciso decidir sobre o B-20 (receita fixa de US$ 120 por passageiro) e o B-43 (métrica de CO2).

## Arquivos

- `mission_B.json`, `mission_C.json`, `mission_D.json`: resultados por rota
- `network_A_old_formulation.json`, `network_E0_new_formulation.json`: avaliação da rede
- `../effect_harness.py` e `../mission_effect.py`: scripts usados
