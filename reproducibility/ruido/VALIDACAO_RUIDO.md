# Validação do modelo de ruído

Branch `ruido-validacao`, criado a partir de `mlw-folga` (5cd650a). Código do bug: **B-73** (trajetória, fontes e EPNL) e **B-72** (limite lateral do Anexo 16).

## Conclusão

1. O modelo agora dá valores físicos e responde ao projeto, mas ainda não prevê o nível absoluto com precisão. Contra cinco aeronaves certificadas, ele fica em média **8,2 EPNdB acima** na soma dos três pontos, com desvio-padrão de **4,3**.
2. **O Capítulo 14 não deve ser religado como restrição.** Pelos próprios valores certificados, os quatro Embraer ficam de 3 a 7 EPNdB acima dele e o A320 de 77 t fica em cima do limite. Ele só vale para tipos novos, com pedido de certificação a partir de 31/12/2017 (55 t ou mais) ou de 31/12/2020 (abaixo de 55 t).
3. O **Capítulo 4** (10 EPNdB abaixo da soma do Capítulo 3) é o limite que as cinco cumprem. Se o ruído entrar na otimização, a recomendação é usar esse, com o viés do modelo descontado.
4. A restrição continua **desligada por padrão**. `MDOAIRB_NOISE_CONSTRAINT=4` ou `14` liga.

## O que estava errado

| Parte | Erro | Efeito |
|---|---|---|
| Decolagem | ângulo de subida igual a arctan(T/W), sem arrasto | o E175 passava pelo microfone a cerca de 1.020 m |
| Decolagem | sem o corte de potência que a certificação permite | sobrevoo alto demais |
| Decolagem | ângulo de emissão com frente e traseira trocadas; passo anterior usado no lugar do atual | diretividade invertida |
| Aproximação | CL sem o peso (0,23 em vez de cerca de 1,6), motor ausente, trem recolhido acima de 100 m | ruído de aproximação sem sentido |
| Aeronave | geometria fixa do baseline (B-30) | ruído insensível ao projeto |
| Aeronave | azimute trocado com elevação; expoente e fatores angulares errados; espectros de flap e trem ausentes ou errados | asa, slat e flap com ruído zero bem acima do microfone |
| Jato | avião tratado como parado; tabelas com eixos trocados; equações de 1974 com tabelas do ANOPP; densidades copiadas do exemplo da NASA | nível e espectro errados |
| Fan e turbina | rotação fixa de 4.952 rpm (motor Tay 650); tons na banda errada; amplificação de movimento calculada e não somada | tons errados |
| EPNL | passo de 0,5 s suposto com passos variáveis; log(0) dando −inf; banda de 10 kHz fora da correção de tom | duração errada e valores infinitos |
| Limite | lateral de 88,6 abaixo de 35 t e 94 acima de 400 t; o certo é 94 e 103 | limite errado nos extremos |

O valor de 66 EPNdB e o −inf descritos na avaliação já não apareciam em `mlw-folga`. Lá, o modelo antigo dava somas de 279,6 (E175), 284,5 (E195) e 288,5 (A320), por compensação entre os erros acima.

## 1. Aeronaves reais

MTOW, MLW e dados de motor reais, com a geometria dimensionada pelo MDOAirB. Níveis em EPNdB.

| Aeronave | Sobrevoo: modelo / certificado | Lateral | Aproximação | Diferença na soma |
|---|---|---|---|---|
| E170 | −1,3 | +2,3 | +2,0 | +3,0 |
| E175 | 84,1 / 84,4 | 94,4 / 91,9 | 97,1 / 95,0 | +4,4 |
| E190 | 86,2 / 85,6 | 94,9 / 91,8 | 99,1 / 92,4 | +10,4 |
| E195 | 86,5 / 86,5 | 94,9 / 91,8 | 99,4 / 92,8 | +9,7 |
| A320 | 89,8 / 85,3 | 95,6 / 92,9 | 100,4 / 94,2 | +13,3 |
| **Média (desvio)** | **+0,7 (2,2)** | **+2,7 (0,4)** | **+4,7 (2,4)** | **+8,2 (4,3)** |

(Na linha do E170, só as diferenças.) O erro maior está na aproximação, onde fan e turbina dominam.

Limites para essas aeronaves:

| Aeronave | Soma certificada | Capítulo 4 | Capítulo 14 |
|---|---|---|---|
| E170 | 271,3 | 271,4 | 264,4 |
| E175 | 271,3 | 271,7 | 264,7 |
| E190 | 269,8 | 273,8 | 266,8 |
| E195 | 271,1 | 274,0 | 267,0 |
| A320 (77,0 t) | 272,4 | 279,3 | 272,3 |

O A320 está em cima do limite do Capítulo 14: perde por 0,1 a 77,0 t, e a versão de 73,5 t passa (270,9 contra 271,7). Os quatro Embraer ficam de 3 a 7 EPNdB acima.

## 2. Aeronaves dimensionadas pelo MDOAirB

"Soma sem viés" desconta 0,7, 2,7 e 4,7 EPNdB (média da tabela 1) antes de comparar com o limite.

| Aeronave | MTOW [kg] | Sobrevoo / lateral / aproximação | Soma sem viés | Capítulo 4 | Capítulo 14 |
|---|---|---|---|---|---|
| E175 | 37.905 | 86,4 / 94,3 / 96,6 | 269,2 | 271,6 | 264,6 |
| E195 | 52.317 | 89,0 / 95,7 / 98,4 | 275,0 | 274,3 | 267,3 |
| A320 | 71.669 | 91,5 / 96,8 / 99,6 | 279,8 | 278,4 | 271,4 |

O E195 e o A320 passam do Capítulo 4 por 0,7 e 1,4 EPNdB, menos que o desvio do modelo. A causa provável é o motor 10 do banco: o núcleo sai a cerca de 500 m/s, com razão de velocidades de 0,51. O MTOW das três não mudou com a revisão.

## 3. O que a restrição faria com o banco de motores

Cada motor do banco foi posto no E195 real, com o diâmetro ajustado para 81,4 kN. Dos 45 motores, 34 fecham o ciclo nesse ponto.

| Limite | Motores que passam |
|---|---|
| Capítulo 4 (274,0) | 7 de 34 |
| Capítulo 14 (267,0) | 0 de 34 |

A soma sem viés vai de 268,0 a 296,6. O Capítulo 14 eliminaria todos os motores nessa classe, e o Capítulo 4 já restringe muito. Parte disso vem do banco, que tem ciclos com jato muito rápido.

## Limitações

- **O viés foi estimado nas mesmas cinco aeronaves** em que é testado, de duas famílias. Não há amostra independente.
- Hipóteses sem fonte que mais pesam, com o efeito na diferença média da soma (hoje +8,2):
  - tratamento acústico de 10, 2 e 17 dB, herdado do código original: sem ele, +25,4; com 10 dB na descarga em vez de 2, +3,0;
  - 38 pás e 80 palhetas no fan: com 26 e 60, +10,6;
  - carga do fan de 0,25: com 0,30, continua +8,2;
  - reflexão no solo de 3 dB.
- Dados de motor conferidos nas páginas abaixo: diluição, razão de pressão e diâmetro do CF34-8E; razão de pressão do CF34-10E; empuxo e diluição do CFM56-5B4.
- Dados de motor nominais, sem fonte conferida: empuxo de 63,4 kN do CF34-8E5 (a GE dá 64,5 kN como máximo do CF34-8E); empuxo de 81,4 kN e diluição do CF34-10E5 (a GE dá 89 kN como máximo do CF34-10E); diâmetro de 53 pol do CF34-10E5 (a GE dá 57 pol como máximo); diâmetro e razão de pressão de 27,1 do CFM56-5B4. A Wikipedia dá 32,6 para essa razão de pressão, e com esse valor só a lateral do A320 muda, em 0,1 EPNdB.
- A razão de pressão do fan não é pública. Foi escolhida para dar 0,75 entre as velocidades dos jatos.
- O jato concorda com o exemplo resolvido da NASA (TM X-71618) a 90 graus, com 0,7 dB de diferença. A 150 graus fica 3,1 dB abaixo, porque o código usa a forma revista do método.
- O Capítulo 14 também exige 1 dB de margem em cada ponto. O código verifica só a soma.
- Turboélices não têm modelo de hélice: o nível sai indefinido e a restrição não é aplicada.

## Custo e banco de aeronaves

O cálculo caiu de cerca de 88 s para cerca de 5 s por aeronave. O banco novo é gerado sem ruído, mas guarda a aeronave completa. O ruído é calculado depois, sobre o banco pronto, sem gerar tudo de novo.

**Decisão de 29/12/2026:** na próxima otimização o ruído só informa e não reprova nenhuma aeronave. Depois do `--finalize`, `python ../reproducibility/ruido/ruido_banco.py OUT` grava `OUT/ruido.csv` com os níveis e as margens de cada aeronave, no mesmo índice usado pela otimização.

## Reproduzir

A partir de `framework/`:

```
python ../reproducibility/ruido/validacao_ruido.py real      # tabela 1
python ../reproducibility/ruido/validacao_ruido.py E195      # tabela 2
python ../reproducibility/ruido/validacao_ruido.py motores   # tabela 3
```

Testes: `python -m pytest tests/test_noise.py`.

## Fontes

- Níveis certificados: [EASA, E170/E175](https://www.easa.europa.eu/en/downloads/8393/en), [EASA, E190/E195](https://www.easa.europa.eu/sites/default/files/dfu/certification-type-certificates-docs-noise-EASA-TCDS-A.071_(IM)_EMBRAER_ERJ_190-09-24052011.pdf), [EASA, A320](https://www.easa.europa.eu/sites/default/files/dfu/TCDSN%20EASA.A.064.3%20Issue7.pdf)
- Limites: [14 CFR 36, apêndice B](https://www.law.cornell.edu/cfr/text/14/appendix-B_to_part_36). Datas do Capítulo 14: [Federal Register, 4/10/2017](https://www.govinfo.gov/content/pkg/FR-2017-10-04/html/2017-21092.htm)
- Motores: [GE CF34-8E](https://www.geaerospace.com/sites/default/files/2022-03/CF34-8E-Datasheet.pdf), [GE CF34](https://www.geaerospace.com/commercial/engines/cf34-engine), [CFM56 na Wikipedia](https://en.wikipedia.org/wiki/CFM56)
- Métodos: NASA NTRS 19820012073 (ANOPP), 19750017876 (Heidmann), 19740027003 (Stone); [atenuação lateral, SAE AIR 5662](https://mit-lae.github.io/pyna/_sources/lateral_attenuation.rst.txt)
