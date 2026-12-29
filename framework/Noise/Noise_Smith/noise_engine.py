"""
MDOAirB

Description:
    - Ruído do motor turbofan: fan, combustor, turbina e jato

Reference:
    - Fan: Heidmann, NASA TM X-71763 (1975)
    - Jato: Stone, NASA TM X-71618 (1974), na forma do ANOPP, NASA TM-83199 parte 2, seção 8.6
    - Combustor: Matta, no manual do ANOPP, NASA TM-83199 parte 2, seção 8.2
    - Turbina: SMITH, M.J.T - Aircraft Noise (1989)

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from framework.Attributes.Atmosphere.atmosphere_ISA_deviation import atmosphere_ISA_deviation
from framework.Performance.Engine.engine_performance import nozzle_flow_function, turbofan

M_TO_FT = 1/0.3048
KT_TO_MS = 0.514444
R_AIR = 287.05
REFERENCE_PRESSURE = 2e-5       # [Pa]
FREQUENCIES = np.array([50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250,
                        1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000], dtype=float)
ANGLES = np.arange(0, 181, 10)

# Hipóteses de projeto do motor. Não há dado delas no deck.
FAN_LOADING = 0.25              # dh/U_ponta²; CFM56-5B e CF34-8E ficam perto disso
FAN_BLADES = 38
FAN_VANES = 80
FAN_ROTOR_STATOR_SPACING = 200  # [% da corda]
TURBINE_BLADES = 76
TURBINE_TIP_MACH = 0.50         # no ponto de projeto
TURBINE_SPACING = 0.50
PLUG_GAP_TO_DIAMETER = 0.150/0.744  # proporção do bocal do exemplo de Stone (1974)
# Atenuação do revestimento acústico [dB]. Valores do código original, sem fonte.
LINER_INLET = 10.0
LINER_DISCHARGE = 2.0
LINER_COMBINATION_TONES = 17.0

FREQUENCY_SHIFT_VELOCITY_RATIO = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
FREQUENCY_SHIFT_AREA = np.linspace(0, 1.7, 35)      # log10(1 + A2/A1)
# ANOPP 8.6, tabela IV: uma linha por razão de velocidades
FREQUENCY_SHIFT = np.array([
        [0, 4, 7, 11, 14, 16, 19, 21, 24, 25, 27, 28, 28, 29, 29, 30, 30, 30, 30, 30, 30, 30, 30,
     30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        [0, 5, 9, 13, 17, 21, 25, 28, 31, 35, 38, 41, 43, 46, 48, 51, 53, 55, 57, 59, 61, 63, 65,
     66, 68, 69, 71, 72, 73, 74, 76, 77, 78, 79, 80],
        [0, 6, 12, 18, 23, 28, 33, 37, 41, 45, 48, 51, 53, 56, 59, 61, 64, 65, 67, 69, 71, 73, 74,
     75, 77, 78, 79, 81, 82, 83, 84, 85, 86, 87, 88],
        [0, 5, 10, 15, 20, 25, 29, 33, 37, 40, 43, 46, 48, 52, 54, 56, 59, 61, 63, 64, 65, 68, 69,
     70, 72, 73, 74, 75, 76, 77, 78, 80, 81, 82, 82.5],
        [0, 4, 8, 12, 16, 20, 23, 26, 30, 32, 35, 38, 41, 43, 45, 48, 50, 52, 54, 56, 58, 60, 61,
     63, 65, 66, 67, 69, 70, 71, 73, 74, 75, 76, 77],
])/100

JET_SPECTRUM_ANGLE = np.array([110, 120, 130, 140, 150, 160, 170, 180], dtype=float)
JET_SPECTRUM_LOG_STROUHAL = np.linspace(-1.7, 1.9, 37)
# ANOPP 8.6, tabela II: uma linha por ângulo efetivo
JET_SPECTRUM = -np.array([
        [39.1, 36.8, 34.5, 32.3, 30, 27.7, 25.4, 23.2, 21.1, 19.1, 17.4, 15.9, 14.7, 13.7, 12.8,
     12.1, 11.6, 11.3, 11.1, 11.2, 11.3, 11.7, 12.3, 13, 13.7, 14.6, 15.6, 16.7, 17.8, 18.9, 20.1,
     21.3, 22.4, 23.6, 24.8, 26, 27.2],
        [42.4, 40, 37.6, 35.2, 32.8, 30.4, 28, 25.6, 23.2, 20.8, 18.5, 16.2, 14.1, 12.2, 10.9, 10.2,
     9.9, 10.2, 10.6, 11.1, 11.8, 12.7, 13.7, 14.7, 15.8, 16.9, 18, 19.2, 20.4, 21.6, 22.8, 24,
     25.2, 26.4, 27.6, 28.8, 30],
        [43, 40.2, 37.4, 34.6, 31.8, 29, 26.2, 23.4, 20.6, 17.8, 15.2, 13.1, 11.5, 10.2, 9.6, 9.3,
     9.6, 10.2, 11.4, 12.7, 14, 15.3, 16.6, 18, 19.3, 20.7, 22, 23.4, 24.7, 26.1, 27.5, 28.8, 30.2,
     31.5, 32.8, 34.1, 35.5],
        [44.5, 41.3, 38.2, 35, 31.8, 28.7, 25.5, 22.4, 19.3, 16.1, 13.2, 11.3, 10, 9.4, 9.1, 9.4,
     9.9, 10.9, 12.4, 14, 15.6, 17.2, 18.8, 20.4, 22.1, 23.7, 25.3, 26.9, 28.5, 30.1, 31.7, 33.3,
     34.9, 36.5, 38.1, 39.7, 41.3],
        [42.4, 39.3, 36.2, 33.1, 29.9, 26.9, 23.6, 20.5, 17.5, 14.7, 12.1, 9.9, 8.3, 7.7, 8.3, 9.7,
     11.6, 13.4, 15.2, 17, 18.8, 20.6, 22.3, 24.1, 25.9, 27.7, 29.5, 31.3, 33.1, 34.9, 36.7, 38.5,
     40.3, 42, 43.8, 45.6, 47.4],
        [36.4, 31.9, 27.9, 24.3, 21.1, 18.3, 15.9, 13.8, 12.1, 10.8, 9.9, 9.2, 8.7, 9.2, 10.2, 12,
     13.9, 15.8, 17.7, 19.6, 21.5, 23.4, 25.3, 27.2, 29.1, 31, 32.9, 34.8, 36.7, 38.6, 40.5, 42.4,
     44.3, 46.2, 48.1, 50, 51.9],
        [32.8, 28.7, 25, 21.7, 18.8, 16.3, 14.1, 12.3, 10.9, 9.8, 9, 8.5, 9, 10, 11.8, 13.8, 15.8,
     17.8, 19.8, 21.8, 23.8, 25.8, 27.8, 29.8, 31.8, 33.8, 35.8, 37.8, 39.8, 41.8, 43.8, 45.8, 47.8,
     49.8, 51.8, 53.8, 55.8],
        [29.4, 25.6, 22.2, 19.2, 16.6, 14.3, 12.4, 10.9, 9.7, 8.9, 8.4, 8.9, 9.9, 11.8, 13.9, 16,
     18.1, 20.2, 22.3, 24.4, 26.5, 28.6, 30.7, 32.8, 34.9, 37, 39.1, 41.2, 43.3, 45.4, 47.5, 49.6,
     51.7, 53.8, 55.9, 58, 60.1],
])

JET_DIRECTIVITY = np.array([0, -0.51, -1.07, -1.56, -1.98, -2.55, -3.00, -3.50])      # tabela III
# B-73: estas duas tabelas entravam no interp2d com os eixos trocados
_frequency_shift = RegularGridInterpolator(
    (FREQUENCY_SHIFT_VELOCITY_RATIO, FREQUENCY_SHIFT_AREA), FREQUENCY_SHIFT)
_jet_spectrum = RegularGridInterpolator(
    (JET_SPECTRUM_ANGLE, JET_SPECTRUM_LOG_STROUHAL), JET_SPECTRUM)


def add_levels(*levels):
    """Soma de níveis em energia [dB]."""
    return 10*np.log10(sum(10**(0.1*np.asarray(level)) for level in levels))


def ambient(altitude):
    """T [K], p [Pa], rho [kg/m3], mu [Pa s] e c [m/s] na altitude em metros."""
    _, _, _, T, p, rho, mu, a = atmosphere_ISA_deviation(altitude*M_TO_FT, 0)
    return T, p, rho, mu, a*KT_TO_MS


def fan_face_mach(flow, T0, P0, area):
    """Mach axial na face do fan, pela vazão total."""
    gamma = 1.4
    target = flow*np.sqrt(T0)/(area*P0)*np.sqrt(R_AIR/gamma)

    def error(mach):
        return mach*(1 + 0.2*mach**2)**-3 - target
    return 1.0 if error(1.0) <= 0 else brentq(error, 0, 1)


def engine_state(altitude, velocity, throttle, vehicle):
    """
    Description:
        - Estado termodinâmico do motor usado pelas fontes de ruído
    Inputs:
        - altitude - [m]
        - velocity - true airspeed [m/s]
        - throttle - throttle position [1.0 = 100%]
        - vehicle - dictionary containing aircraft parameters
    """
    T, p, rho, _, c = ambient(altitude)
    # turbofan() escreve no dicionário do motor; trabalha-se numa cópia
    vehicle = dict(vehicle, engine=dict(vehicle['engine']))
    # B-73: a altitude ia em metros para funções que pedem pés
    thrust, _, _ = turbofan(altitude*M_TO_FT, velocity/c, throttle, vehicle)
    engine = vehicle['engine']
    T0, P0 = engine['total_temperatures'], engine['total_pressures']
    core_flow, bypass_flow = engine['fuel_flows'][:2]
    core_velocity, bypass_velocity = engine['gas_exit_speeds'][:2]
    fan_diameter = engine['fan_diameter']
    rise = T0[7] - T0[2]
    cp = 1004.7
    # B-73: a rotação era 4952 rpm (Tay 650) para qualquer diâmetro de fan. Aqui
    # a velocidade de ponta sai do trabalho do fan.
    tip_speed = np.sqrt(cp*max(rise, 1e-3)/FAN_LOADING)
    axial = fan_face_mach(core_flow + bypass_flow, T0[2], P0[2], np.pi*fan_diameter**2/4)
    c_face = np.sqrt(1.4*R_AIR*T0[2]/(1 + 0.2*axial**2))
    core_static = T0[6] - core_velocity**2/(2*1150.0)
    return dict(
        thrust=float(thrust), fan_flow=core_flow + bypass_flow, core_flow=core_flow,
        fan_temperature_rise=rise, fan_tip_mach=tip_speed/c_face,
        fan_relative_mach=np.hypot(tip_speed/c_face, axial),
        blade_passing=FAN_BLADES*tip_speed/(np.pi*fan_diameter),
        shaft_frequency=tip_speed/(np.pi*fan_diameter), tip_speed=tip_speed,
        T03=T0[3], T04=T0[4], P03=P0[3], turbine_extraction=T0[4] - T0[8],
        core_area=engine['exit_areas'][1], bypass_area=engine['exit_areas'][2],
        core_velocity=core_velocity, bypass_velocity=bypass_velocity,
        core_temperature=T0[6], bypass_temperature=T0[7],
        core_density=p/(R_AIR*core_static), T=T, p=p, rho=rho, c=c,
        mach=velocity/c, velocity=velocity)


def engine_states(altitude, velocity, throttle, vehicle):
    """Estado do motor em cada ponto da trajetória, como vetores coluna."""
    states = [engine_state(h, v, t, vehicle) for h, v, t in
              np.broadcast(altitude, velocity, throttle)]
    return {k: np.array([float(s[k]) for s in states])[:, None] for k in states[0]}


def noise_engine(state, design, theta):
    """
    Description:
        - Ruído de um motor a 1 m, em campo livre e sem absorção
    Inputs:
        - state - engine_states ao longo da trajetória
        - design - engine_state na decolagem estática
        - theta - ângulo entre a direção de voo e o observador [deg]; 0 = à frente
    Outputs:
        - dict com o SPL de cada fonte [dB], tempo x frequência
    """
    theta = np.asarray(theta, dtype=float).reshape(-1, 1)
    return dict(fan=fan(state, design, theta), combustor=combustion_chamber(state, design, theta),
                turbine=turbine(state, design, theta), jet=nozzle(state, theta))


def doppler(state, theta):
    return 1 - state['mach']*np.cos(np.radians(theta))


def tone_levels(level, fundamental, harmonics):
    """Põe cada harmônico na banda de 1/3 de oitava que o contém."""
    n = len(level)
    energy = np.zeros((n, 24))
    for k, offset in harmonics:
        band = np.rint(10*np.log10(k*fundamental[:, 0]/1000)).astype(int) + 13
        inside = (band >= 0) & (band < 24)
        rows = np.arange(n)[inside]
        energy[rows, band[inside]] += 10**(0.1*(level + offset)[inside, 0])
    return energy


def fan(state, design, theta):
    """Heidmann, sem distorção na entrada (condição de voo) e sem IGV."""
    M, Mt, Md = state['fan_relative_mach'], state['fan_tip_mach'], design['fan_relative_mach']
    shift = doppler(state, theta)
    f = FREQUENCIES*shift
    fb = state['blade_passing']
    # B-73: a vazão é a total do fan, não só a do bypass
    base = 20*np.log10(state['fan_temperature_rise']/0.555) + 10*np.log10(state['fan_flow']/0.4536)
    design_term = 20*np.log10(max(Md, 1.0))

    def directivity(angles, values):
        # extrapolação linear nas pontas, como pede o relatório
        out = np.interp(theta, angles, values)
        low = values[0] + (theta - angles[0])*(values[1] - values[0])/(angles[1] - angles[0])
        high = values[-1] + (theta - angles[-1])*(values[-1] - values[-2])/(angles[-1] - angles[-2])
        return np.where(theta < angles[0], low, np.where(theta > angles[-1], high, out))

    broadband_shape = -5/np.log(10)*(np.log(f/(2.5*fb))/np.log(2.2))**2
    # B-73: em voo a correção de espaçamento não satura em RSS = 100
    spacing = np.log10(FAN_ROTOR_STATOR_SPACING/300)

    inlet_broadband = base + 58.5 + design_term - 20*np.log10(np.maximum(M/0.9, 1)) - 5*spacing \
        + directivity([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
                      [-2, -1, 0, 0, 0, -2, -4.5, -7.5, -11, -15, -19.5, -25]) \
        + broadband_shape - LINER_INLET
    outlet_angles = [60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180]
    outlet_broadband = base + 60 + design_term - 20*np.log10(np.maximum(M, 1)) - 5*spacing \
        + directivity(outlet_angles, [-15.8, -11.5, -8, -5, -2.7, -1.2, -0.3, 0, -2, -6, -10, -15, -20]) \
        + broadband_shape - LINER_DISCHARGE

    if Md > 1:
        inlet_peak = np.where(M <= 0.72, 60.5 + design_term, np.minimum(
            60.5 + design_term + 50*np.log10(M/0.72), 59.5 + 80*np.log10(Md/M)))
    else:
        inlet_peak = 60.5 + 50*np.log10(np.maximum(M/0.72, 1))
    cutoff = Mt/abs(1 - FAN_VANES/FAN_BLADES)
    fundamental = np.where((cutoff <= 1.05) & (Mt <= 1.05), -8.0, 0.0)
    harmonics = [(1, fundamental)] + [(k, 3.0 - 3*k) for k in range(2, 11)]
    inlet_tone = base + inlet_peak - 10*spacing - LINER_INLET \
        + directivity([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                      [-3, -1.5, 0, 0, 0, -1.2, -3.5, -6.8, -10.5, -14.5, -19])
    outlet_tone = base + 63 + design_term - 20*np.log10(np.maximum(M, 1)) - 10*spacing - LINER_DISCHARGE \
        + directivity(outlet_angles, [-15, -11, -8, -5, -3, -1, 0, 0, -2, -5.5, -9, -13, -18])
    tones = tone_levels(inlet_tone, fb/shift, harmonics) + tone_levels(outlet_tone, fb/shift, harmonics)

    combination = np.zeros_like(f)
    combination_directivity = directivity([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 180],
                                          [-9.5, -8.5, -7, -5, -2, 0, 0, -3.5, -7.5, -9, -13.5])
    for order, peak_mach, peak, at_two, rise, fall in (
            (2, 1.146, 76.5, 64.5, 30, 30), (4, 1.322, 77.5, 68.5, 50, 50), (8, 1.610, 71.2, 66.5, 50, 30)):
        level = np.interp(M, [1, peak_mach, 2], [30, peak, at_two])
        x = np.log10(order*f/fb)
        spectrum = np.where(x <= 0, rise*x, -fall*x)
        combination += (M > 1)*10**(0.1*(base + level + combination_directivity + spectrum
                                         - LINER_COMBINATION_TONES))
    total = 10**(0.1*inlet_broadband) + 10**(0.1*outlet_broadband) + tones + combination
    # B-73: a amplificação por movimento era calculada e não somada
    return 10*np.log10(total) - 40*np.log10(shift)


def combustion_chamber(state, design, theta):
    """
    Matta (ANOPP 8.2). B-73: o termo de temperatura e pressão entrava sem o
    quadrado, sem a atenuação na turbina, e o espectro usava um só ramo.
    """
    log_directivity = np.interp(theta, ANGLES, [
        -.85, -.80, -.75, -.70, -.65, -.60, -.54, -.44, -.32, -.16, .06, .35, .50, .37, .16, -.20,
        -.55, -.80, -.90])
    shift = doppler(state, theta)
    x = np.log10(FREQUENCIES*shift/400)
    log_spectrum = np.interp(x, np.linspace(-1.1, 1.6, 28), [
        -4.30, -3.85, -3.35, -2.85, -2.40, -2.00, -1.65, -1.35, -1.10, -.95, -.80, -.80, -.85, -.95, -1.15,
        -1.40, -1.65, -1.95, -2.35, -2.70, -3.15, -3.55, -4.00, -4.40, -4.75, -5.25, -5.70, -6.20])
    rho, c = state['rho'], state['c']
    power = 8.85e-7*state['core_flow']/(rho*c)*((state['T04'] - state['T03'])/state['T03'])**2 \
        * (state['P03']/state['p'])**2*(design['turbine_extraction']/state['T'])**-4
    return 10*(np.log10(power/(4*np.pi)) + log_directivity + log_spectrum) - 40*np.log10(shift) \
        + 20*np.log10(rho*c**2/REFERENCE_PRESSURE)


def turbine(state, design, theta):
    """Correlação de Smith, dada a 45,72 m (150 ft)."""
    broadband_directivity = np.interp(theta, ANGLES, [
        -37, -33, -29, -25, -21, -17, -13, -10, -7, -4, -1.25, 0, -1.4, -5, -9, -14, -19, -24, -29])
    tone_directivity = np.interp(theta, ANGLES, [
        -48.2, -42.9, -37.6, -32.3, -27, -21.7, -18, -14, -10, -5.5, -2.3, 0, -2.1, -8, -14, -20, -26, -32,
        -38])
    shift = doppler(state, theta)
    c = state['c']
    # mesma árvore do fan: a velocidade de ponta acompanha a rotação
    tip_speed = TURBINE_TIP_MACH*c*state['tip_speed']/design['tip_speed']/0.305
    flow = state['core_flow']/0.4536
    f0 = np.minimum(TURBINE_BLADES*state['shaft_frequency']/shift, 10000)
    x = np.log10(FREQUENCIES/f0)
    broadband = 10*np.log10((tip_speed*340.3/c)**3*flow*shift**-4) + broadband_directivity - 10 \
        + np.where(x < 0, 10*x, -20*x)
    tone = 10*np.log10(tip_speed**0.6*(340.3/c)**3*flow*TURBINE_SPACING*shift**-4) + tone_directivity + 56
    return 10*np.log10(10**(0.1*broadband) + tone_levels(tone, f0, [(1, 0.0)])) + 20*np.log10(45.72)


def nozzle(state, theta):
    """
    Description:
        - Ruído de mistura do jato coaxial com plugue: método de Stone na forma do
          ANOPP (seção 8.6), equações 1 a 17. B-73: o código misturava as equações
          de 1974 com as tabelas do ANOPP, sem a directividade que as acompanha.
    """
    V1, V2 = np.maximum(state['core_velocity'], 1.0), state['bypass_velocity']
    area_ratio, velocity_ratio = state['bypass_area']/state['core_area'], V2/V1
    A1, T1, T2 = state['core_area'], state['core_temperature'], state['bypass_temperature']
    c, rho = state['c'], state['rho']
    V, density = V1/c, state['core_density']/rho
    # B-73: o ruído do jato era calculado com o avião parado
    M = np.minimum(state['velocity']/c, 0.95*V)
    cos_theta = np.cos(np.radians(theta))
    angle = theta*V**0.1
    clipped_angle = np.clip(angle, 110, 180)

    def convection(speed):
        return (1 + 0.62*speed*cos_theta)**2 + (0.124*speed)**2
    in_flight = V*(1 - M/V)**(2/3)
    w0 = (2*V**3.5 - 0.6)/(V**3.5 + 0.6)
    dw = 1.8*(in_flight**3.5 - V**3.5)/((0.6 + in_flight**3.5)*(0.6 + V**3.5))
    p2 = 2.502e-6*A1*density**(w0 + dw)*V**7.5*(1 - M/V)**5/(convection(V - M)**1.5*(1 - M*cos_theta))

    # B-73: altura e diâmetro do plugue eram os do exemplo de Stone (0,15 m), com uma
    # relação de áreas errada; vale A = pi h (D - h), e Dh = 2h
    ratio = PLUG_GAP_TO_DIAMETER
    diameter_ratio2 = ratio/(1 - ratio)                 # (Dh/De)^2
    plug = (0.10 + 2*diameter_ratio2/(1 + diameter_ratio2))**0.3
    m = np.where(area_ratio < 29.7, 1.1*np.sqrt(area_ratio), 6.0)
    coaxial = np.sqrt(T1/T2)*((1 - np.minimum(velocity_ratio, 1))**m
                              + 1.2*(1 + area_ratio*velocity_ratio**2)**4/(1 + area_ratio)**3)

    shift = _frequency_shift(np.hstack([
        np.clip(velocity_ratio, 0.2, 1.0), np.clip(np.log10(1 + area_ratio), 0, 1.7)]))[:, None]
    strouhal = FREQUENCIES*np.sqrt(4*A1/np.pi)/(V1*(1 - M/V))*(1 - M*cos_theta) \
        * (T1/state['T'])**(0.4*(1 + np.cos(np.radians(angle)))) \
        * np.sqrt(convection(V - M)/convection(V))*diameter_ratio2**0.2/(1 - shift*T2/T1)
    points = np.stack(np.broadcast_arrays(clipped_angle, np.clip(np.log10(strouhal), -1.7, 1.9)), axis=-1)
    directivity = np.interp(clipped_angle, JET_SPECTRUM_ANGLE, JET_DIRECTIVITY)
    return 10*np.log10(p2*plug*coaxial) + directivity + _jet_spectrum(points) \
        + 20*np.log10(rho*c**2/REFERENCE_PRESSURE)
