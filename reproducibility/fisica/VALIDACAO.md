# Validação do dimensionamento contra aeronaves reais

Branch `fisica-revisao` (motor corrigido + revisão física B-05, B-47 a B-62).
Script: `python ../reproducibility/fisica/validacao_aeronaves.py E195` (a partir de `framework/`).

Entradas: asa, enflechamento, passageiros, fileiras e alcance próximos dos reais; ciclo 10 do deck (parecido com CFM56/CF34). O fan é dimensionado pelo T/W exigido.

| Aeronave | Entrada (pax / alcance) | MTOW modelo | MTOW real | Erro | OEW modelo | OEW real | Erro | T/W | Fan |
|---|---|---|---|---|---|---|---|---|---|
| E175 | 78 / 2000 nm | 37.905 kg | 38.790 kg | −2,3% | 21.767 kg | 21.890 kg | −0,6% | 0,297 | 1,16 m |
| E195 | 108 / 2300 nm | 52.317 kg | 52.290 kg | +0,1% | 29.083 kg | 28.970 kg | +0,4% | 0,295 | 1,36 m |
| A320 | 150 / 3000 nm | 71.669 kg | 78.000 kg | −8,1% | 37.127 kg | 42.600 kg | −12,8% | 0,282 | 1,55 m |

Valores reais aproximados, de dados públicos dos fabricantes (MTOW das versões LR).
Sem fator de calibração (MDOAIRB_OEW_CALIBRATION = 1,0). O A320 fica leve: as fórmulas de fuselagem e sistemas subestimam o narrowbody de 6 fileiras.

Antes da revisão física (código da tese + motor antigo): E175 −6,5% / −7,4%, E195 +3,2% / −3,5%, A320 −9,1% / −14,2% (MTOW / OEW), com L/D de cruzeiro ~14 e cruzeiro sempre no MMO.
