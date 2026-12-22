"""
MDOAirB

Description:
    - This module caculates the turbofan performance based in EngineSim from NASA

Reference:
    - EngineSim, NASA

TODO's:
    -

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Last modification: July 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
# =============================================================================
# IMPORTS
# =============================================================================
import numpy as np
from scipy import optimize
import math

# from framework.Attributes.Atmosphere.atmosphere import atmosphere
from framework.Attributes.Atmosphere.atmosphere_ISA_deviation import atmosphere_ISA_deviation
from framework.Attributes.Atmosphere.temperature_dependent_air_properties import FAIR
# =============================================================================
# CLASSES
# =============================================================================


class InfeasibleEngineCycle(ValueError):
    """O ciclo pedido (BPR, FPR, OPR, TIT) não fecha no ponto de projeto."""



# =============================================================================
# FUNCTIONS
# =============================================================================


R_AIR = 287.2933            # [J/(kg K)]
EFFICIENCIES = {'inlet': 0.99, 'fan': 0.89, 'compressor': 0.86, 'combustor': 0.99,
                'turbine': 0.90, 'nozzle': 0.99}
# Vazão corrigida na face do fan no ponto de projeto, como fração da vazão
# bloqueada (0,75 equivale a Mach 0,5 na face; é o valor do EngineSim)
FAN_FACE_FLOW_FRACTION = 0.75
# Limite de rotação corrigida: T0_4/T0_2 até 10% acima do ponto de projeto. Sem
# ele, com manete cheia em altitude, o fan passaria mais ar que a vazão bloqueada.
# Motores reais em cruzeiro (tests/test_engine.py) pedem até 1,07.
MAX_CORRECTED_TEMPERATURE_RATIO = 1.10
# Consumo em marcha lenta como fração do de decolagem (ciclo LTO da ICAO: ~10%)
IDLE_FUEL_FRACTION = 0.10
# Abaixo disto o jato do núcleo quase não tem pressão e o bocal teria área enorme
MIN_DESIGN_NOZZLE_PRESSURE_RATIO = 1.02


def critical_pressure_ratio(gamma):
    """Razão P0/P em que um bocal convergente bloqueia."""
    return ((gamma + 1)/2)**(gamma/(gamma - 1))


def nozzle_flow_function(npr, gamma):
    """m*sqrt(T0)/(A*P0) [SI] num bocal convergente com razão de pressão npr = P0/Pa."""
    if npr <= 1:
        return 0.0
    pr = min(npr, critical_pressure_ratio(gamma))
    mach_exit = np.sqrt(2/(gamma - 1)*(pr**((gamma - 1)/gamma) - 1))
    return np.sqrt(gamma/R_AIR)*mach_exit * \
        (1 + (gamma - 1)/2*mach_exit**2)**(-(gamma + 1)/(2*(gamma - 1)))


def convergent_nozzle(P0, T0, gamma, P_ambient, efficiency):
    """
    Description:
        - Bocal convergente. Se bloqueado, a saída fica sônica e a pressão que
          sobra entra como empuxo de pressão, (pe - pa)*A/m.
    Outputs:
        - exit velocity - [m/s]
        - specific gross thrust - [N/(kg/s)]
    """
    if P0 <= P_ambient:
        return 0.0, 0.0
    P_exit = max(P_ambient, P0/critical_pressure_ratio(gamma))
    T_ideal = T0*(P_exit/P0)**((gamma - 1)/gamma)
    cp = gamma*R_AIR/(gamma - 1)
    velocity = np.sqrt(2*cp*(T0 - T_ideal)*efficiency)
    T_exit = T0 - velocity**2/(2*cp)
    area_per_flow = R_AIR*T_exit/(P_exit*velocity)
    return velocity, velocity + (P_exit - P_ambient)*area_per_flow


def combustor_fuel_air_ratio(T0_3, T0_4, efficiency, heating_value):
    """Balanço de entalpia no combustor, com cp variável com a temperatura."""
    h_3 = FAIR(item=1, f=0, T=T0_3)[1]
    h_4 = FAIR(item=1, f=0, T=T0_4)[1]
    return (h_4 - h_3)/(efficiency*heating_value - h_4)


def turbofan(altitude, mach, throttle_position, vehicle):
    """
    Description:
        - This functioncaculates the turbofan performance based in EngineSim from NASA
    Inputs:
        - altitude - [ft]
        - mach - mach number
        - throttle_position - throttle position [1.0 = 100%]
        - vehicle - dictionary containing aircraft parameters
    Outputs:
        - force - [N]
        - fuel_flow - [kg/hr]
        - vehicle - dictionary containing aircraft parameters
    """
    engine = vehicle['engine']

    fan_pressure_ratio = engine['fan_pressure_ratio']
    compressor_pressure_ratio = engine['compressor_pressure_ratio']
    bypass_ratio = engine['bypass']
    fan_diameter = engine['fan_diameter']
    turbine_inlet_temperature = engine['turbine_inlet_temperature']

    # ----- MOTOR DATA INPUT --------------------------------------------------
    fan_disk_area = np.pi*(fan_diameter**2)/4
    compressor_compression_rate = compressor_pressure_ratio / \
        fan_pressure_ratio  # taxa de compressão fornecida pelo compressor
    combustor_compression_ratio = 0.99     # razão de pressão do combustor
    # temperatura na entrada da turbina
    inlet_turbine_temperature = turbine_inlet_temperature
    # at takeoff 10# increase in turbine temperatute for 5 min
    inlet_turbine_temperature_takeoff = turbine_inlet_temperature
    thermal_energy = 43260000   # Poder calorífico (J/kg)

    # ----- DESIGN POINT ------------------------------------------------------

    design_mach = 0
    design_altitude = 0
    design_throttle_position = 1.0

    # ------ EFICIÊNCIAS ------------------------------------------------------

    # Eficiências isentrópicas típicas de motores em serviço (Mattingly)
    inlet_efficiency = EFFICIENCIES['inlet']
    compressor_efficiency = EFFICIENCIES['compressor']
    combustion_chamber_efficiency = EFFICIENCIES['combustor']
    turbine_efficiency = EFFICIENCIES['turbine']
    nozzle_efficiency = EFFICIENCIES['nozzle']
    fan_efficiency = EFFICIENCIES['fan']

    # Atualizado tabela acima em setembro de 2013 de acordo com as anotacoes
    # de aula do Ney
    # ------ TEMPERATURE RATIOS -----------------------------------------------
    temperature_ratio = 1

    # #########################################################################
    # #########  G E T  T H E R M O - DESIGN MODE #############################

    # ------ PRESSURE RATIOS --------------------------------------------------

    inlet_pressure_ratio = inlet_efficiency
    compressor_pressure_ratio = compressor_compression_rate
    combustor_pressure_ratio = combustor_compression_ratio
    fan_pressure_ratio = fan_pressure_ratio

    # ------ FREE STREAM ------------------------------------------------------
    gamma = 1.4                             # gamma do programa
    R = 287.2933                           # R do programa

    _,_,_, T_0, P_0,_, _,_= atmosphere_ISA_deviation(design_altitude, 0)

    T0_0 = (1 + (gamma-1)/2*design_mach**2)*T_0     # temperatura total
    P0_0 = P_0*(T0_0/T_0)**(gamma/(gamma-1))  # pressão total
    a0 = np.sqrt(gamma*R*T_0)                  # velocidade do som
    u0 = design_mach*a0                           # velocidade de vôo

    # ------ TEMPERATURE RATIOS -----------------------------------------------
    # ----- ENTRADA DE AR -----------------------------------------------------
    P0_1 = P0_0
    T0_1 = T0_0

    # ----- INLET -------------------------------------------------------------
    T0_2 = T0_1
    P0_2 = P0_1*inlet_pressure_ratio
    T0_2_T0_1 = T0_2/T0_1
    # ----- FAN ---------------------------------------------------------------
    _, _, _, _, Cp_2, _, gamma_2, _ = FAIR(item=1, f=0, T=T_0)

    del_h_fan = Cp_2*T0_2/fan_efficiency * \
        ((fan_pressure_ratio)**((gamma_2-1)/gamma_2)-1)
    del_t_fan = del_h_fan/Cp_2
    T0_13 = T0_2 + del_t_fan
    P0_13 = P0_2 * fan_pressure_ratio
    T0_13_T0_2 = T0_13 / T0_2

    # ----- COMPRESSOR --------------------------------------------------------
    _, _, _, _, Cp_4, _, gamma_4, _ = FAIR(item=1, f=0, T=T0_13)
    del_h_c = Cp_4*T0_13/compressor_efficiency * \
        (compressor_pressure_ratio**((gamma_4-1)/gamma_4)-1)
    tau_r_R = T0_0
    pi_cl_R = fan_pressure_ratio
    T_0R = T_0
    del_t_c = del_h_c/Cp_4
    T0_3 = T0_13 + del_t_c
    P0_3 = P0_13 * compressor_pressure_ratio
    T0_3_T0_13 = T0_3 / T0_13

    _, _, _, _, Cp_3, _, _, _ = FAIR(item=1, f=0, T=T0_3)

    tau_cl_R = T0_13_T0_2
    pi_ch_R = compressor_compression_rate

    # ----- COMBUSTOR ---------------------------------------------------------
    T0_4 = design_throttle_position * \
        inlet_turbine_temperature_takeoff    # ponto de projeto
    P0_4 = P0_3 * combustor_pressure_ratio
    T0_4_T0_3 = T0_4 / T0_3

    # ----- HIGHT TURBINE -----------------------------------------------------
    _, _, _, _, Cp_4, _, gamma_4, _ = FAIR(item=1, f=0, T=T0_4)
    del_h_ht = del_h_c
    del_t_ht = del_h_ht / Cp_4

    T0_5 = T0_4 - del_t_ht
    high_pressure_turbine_pressure_ratio = (
        max(1-del_h_ht/(Cp_4*T0_4*turbine_efficiency), 0.0))**(gamma_4/(gamma_4-1))
    P0_5 = P0_4 * high_pressure_turbine_pressure_ratio
    T0_5_T0_4 = T0_5 / T0_4

    # ----- LOWER TURBINE -----------------------------------------------------
    _, _, _, _, Cp_5, _, gamma_5, _ = FAIR(item=1, f=0, T=T0_5)
    del_h_lt = (1 + bypass_ratio)*del_h_fan
    del_t_lt = del_h_lt / Cp_5

    T0_15 = T0_5 - del_t_lt
    low_pressure_turbine_pressure_ratio = (
        max(1-del_h_lt/(Cp_5*T0_5*turbine_efficiency), 0.0))**(gamma_5/(gamma_5-1))
    P0_15 = P0_5 * low_pressure_turbine_pressure_ratio
    T0_15_T0_5 = T0_15 / T0_5

    epr = inlet_pressure_ratio*compressor_pressure_ratio*combustor_pressure_ratio * \
        high_pressure_turbine_pressure_ratio * \
        fan_pressure_ratio*low_pressure_turbine_pressure_ratio
    etr = T0_2_T0_1 * T0_3_T0_13*T0_4_T0_3*T0_5_T0_4*T0_13_T0_2*T0_15_T0_5
    # #########################################################################

    # ########### G E T    G E O M E T R Y  ###################################
    acore = fan_disk_area/(bypass_ratio+1)                   # área do núcleo

    # Bocal do núcleo no ponto de projeto. Se a turbina do fan extrai mais
    # energia do que o gás tem, P0_8 não passa da ambiente e não há escoamento.
    P0_8 = P0_0 * epr
    T0_8 = T0_0 * etr
    if not (np.isfinite(P0_8) and P0_8 > MIN_DESIGN_NOZZLE_PRESSURE_RATIO*P_0):
        raise InfeasibleEngineCycle(
            'BPR={:.2f} FPR={:.2f} OPR={:.1f} TIT={:.0f} K: pressão total no bocal do '
            'núcleo é {:.2f} da ambiente'.format(
                bypass_ratio, engine['fan_pressure_ratio'],
                engine['compressor_pressure_ratio'], turbine_inlet_temperature, P0_8/P_0))

    # Vazão de projeto fixada pela face do fan; o bocal é dimensionado para ela
    _, _, _, _, _, _, gamma_8, _ = FAIR(item=1, f=0, T=T0_8)
    mdot_design = FAN_FACE_FLOW_FRACTION * acore * P0_2/np.sqrt(T0_2) * \
        nozzle_flow_function(np.inf, gamma)
    T0_2_design, P0_2_design = T0_2, P0_2
    design_fuel_flow = mdot_design*combustor_fuel_air_ratio(
        T0_3, T0_4, combustion_chamber_efficiency, thermal_energy)
    a8 = mdot_design*np.sqrt(T0_8)/(P0_8*nozzle_flow_function(P0_8/P_0, gamma_8))
    # área bloqueada equivalente, usada no acoplamento com as turbinas
    a8d = a8*nozzle_flow_function(P0_8/P_0, gamma_8) / \
        nozzle_flow_function(np.inf, gamma_8)
    a4 = a8d * high_pressure_turbine_pressure_ratio * \
        low_pressure_turbine_pressure_ratio/np.sqrt(T0_5_T0_4*T0_15_T0_5)
    a4p = a8d * low_pressure_turbine_pressure_ratio/np.sqrt(T0_15_T0_5)

    if ((design_mach == mach) and (design_altitude == altitude) and (design_throttle_position == throttle_position)):
        designpoint = 1
    else:
        designpoint = 0

    T_0A = T_0
    tau_r_A = T0_0
    pi_cl_A = fan_pressure_ratio
    tau_cl_A = T0_13_T0_2
    pi_ch_A = compressor_pressure_ratio

    if not designpoint:
        # #########################################################################
        # #########  G E T  T H E R M O - WIND TUNNEL TEST ########################
        # disp('passei aqui designpoint')
        Mach = mach
        design_throttle_position = throttle_position

        # ------ FREE STREAM ------------------------------------------------------
        gamma = 1.4                             # gamma do programa
        R = 287.2933                           # R do programa

        _,_,_, T_0, P_0,rho_0, _,a0= atmosphere_ISA_deviation(altitude, 0)
        T0_0 = (1 + (gamma-1)/2*Mach**2)*T_0     # temperatura total
        P0_0 = P_0*(T0_0/T_0)**(gamma/(gamma-1))  # pressão total
        a0 = np.sqrt(gamma*R*T_0)                  # velocidade do som
        u0 = Mach*a0                           # velocidade de vôo

        # ----- ENTRADA DE AR -----------------------------------------------------
        P0_1 = P0_0
        T0_1 = T0_0

        # ----- INLET -------------------------------------------------------------
        T0_2 = T0_1
        P0_2 = P0_1*inlet_pressure_ratio

        # ----- COMBUSTOR ---------------------------------------------------------
        T0_4 = min(design_throttle_position*inlet_turbine_temperature,
                   MAX_CORRECTED_TEMPERATURE_RATIO*inlet_turbine_temperature_takeoff*T0_2/T0_2_design)
        _, _, _, _, Cp_4, _, gamma_4, _ = FAIR(item=1, f=0, T=T0_4)

        # ----- HIGHT TURBINE -----------------------------------------------------
        T0_5_T0_4 = solve_turbine_temperature_ratio(
            a4p/a4, turbine_efficiency, gamma_4)
        T0_5 = T0_4*T0_5_T0_4
        _, _, _, _, Cp_5, _, gamma_5, _ = FAIR(item=1, f=0, T=T0_5)
        del_t_ht = T0_5 - T0_4
        del_h_ht = del_t_ht*Cp_4
        high_pressure_turbine_pressure_ratio = (
            1-(1-T0_5_T0_4)/turbine_efficiency)**(gamma_4/(gamma_4-1))

        # A expansão na turbina de baixa depende de quanto o bocal do núcleo
        # deixa passar (choking = 1 se bloqueado), e isso depende da pressão
        # que sobra depois da turbina.
        def low_spool(choking):
            # ----- LOWER TURBINE -----------------------------------------------------
            T0_15_T0_5 = solve_turbine_temperature_ratio(
                a8*choking/a4p, turbine_efficiency, gamma_5)
            T0_15 = T0_5 * T0_15_T0_5
            _, _, _, _, Cp_15, _, gamma_15, _ = FAIR(item=1, f=0, T=T0_15)
            del_t_lt = T0_15 - T0_5
            del_h_lt = del_t_lt*Cp_5
            low_pressure_turbine_pressure_ratio = (
                1-(1-T0_15_T0_5)/turbine_efficiency)**(gamma_5/(gamma_5-1))

            # ----- FAN ---------------------------------------------------------------
            del_h_fan = del_h_lt / (1+bypass_ratio)
            del_t_fan = -del_h_fan / Cp_2
            T0_13 = T0_2 + del_t_fan
            _, _, _, _, Cp_13, _, gamma_13, _ = FAIR(item=1, f=0, T=T0_13)
            T0_13_T0_2 = T0_13 / T0_2
            fan_pressure_ratio = (
                1-(1-T0_13_T0_2)*fan_efficiency)**(gamma_2/(gamma_2-1))
            tau_r_A = T0_0
            pi_cl_A = fan_pressure_ratio
            T_0A = T_0

            # ----- COMPRESSOR --------------------------------------------------------
            del_h_c = del_h_ht
            del_t_c = -del_h_c / Cp_13

            T0_3 = T0_13 + del_t_c
            _, _, _, _, Cp_3, _, gamma_3, _ = FAIR(item=1, f=0, T=T0_3)
            T0_3_T0_13 = T0_3 / T0_13
            compressor_pressure_ratio = (
                1-(1-T0_3_T0_13)*compressor_efficiency)**(gamma_13/(gamma_13-1))
            T0_4_T0_3 = T0_4 / T0_3

            tau_cl_A = T0_13_T0_2
            pi_ch_A = compressor_pressure_ratio

            # ----- total pressures definition ----------------------------------------
            P0_13 = P0_2 * fan_pressure_ratio
            P0_3 = P0_13 * compressor_pressure_ratio
            P0_4 = P0_3 * combustor_pressure_ratio
            P0_5 = P0_4 * high_pressure_turbine_pressure_ratio
            P0_15 = P0_5 * low_pressure_turbine_pressure_ratio

            # ----- overall pressure & temperature ratios -----------------------------
            # print(compressor_pressure_ratio)
            # print(combustor_pressure_ratio)
            epr = inlet_pressure_ratio*compressor_pressure_ratio*combustor_pressure_ratio * \
                high_pressure_turbine_pressure_ratio * \
                fan_pressure_ratio*low_pressure_turbine_pressure_ratio
            etr = T0_2_T0_1 * T0_3_T0_13*T0_4_T0_3*T0_5_T0_4*T0_13_T0_2*T0_15_T0_5
            return locals()

        def nozzle_choking(npr):
            return nozzle_flow_function(npr, gamma_8)/nozzle_flow_function(np.inf, gamma_8)

        npr_critical = critical_pressure_ratio(gamma_8)
        spool = low_spool(1.0)
        if P0_0*spool['epr']/P_0 < npr_critical:
            def npr_error(npr):
                return P0_0*low_spool(nozzle_choking(npr))['epr']/P_0 - npr
            if npr_error(1.0) <= 0:
                spool = low_spool(0.0)      # sem escoamento no núcleo
            else:
                spool = low_spool(nozzle_choking(
                    optimize.brentq(npr_error, 1.0, npr_critical, xtol=1e-6)))

        T0_13, T0_3, T0_15 = spool['T0_13'], spool['T0_3'], spool['T0_15']
        P0_13, P0_3, P0_4, P0_5, P0_15 = (
            spool[k] for k in ('P0_13', 'P0_3', 'P0_4', 'P0_5', 'P0_15'))
        tau_r_A, pi_cl_A, T_0A = spool['tau_r_A'], spool['pi_cl_A'], spool['T_0A']
        tau_cl_A, pi_ch_A = spool['tau_cl_A'], spool['pi_ch_A']
        epr, etr = spool['epr'], spool['etr']

    # ########### G E T   P E R F O R M A N C E  ##############################
    P0_8 = P0_0 * epr
    T0_8 = T0_0 * etr
    mdot = a8*P0_8/np.sqrt(T0_8)*nozzle_flow_function(P0_8/P_0, gamma_8)  # núcleo [kg/s]

    N1ratio = ((T_0A*tau_r_A*pi_cl_A**((gamma-1)/gamma)-1)/(T_0R*tau_r_R*pi_cl_R**((gamma-1)/gamma)-1))**0.5
    N1A = N1ratio*engine['fan_rotation_ref']

    N2ratio = ((T_0A*tau_r_A*tau_cl_A*pi_ch_A**((gamma-1)/gamma)-1)/(T_0R*tau_r_R*tau_cl_R*pi_ch_R**((gamma-1)/gamma)-1))**0.5
    N2A = N2ratio*engine['compressor_rotation_ref']
    
    fan_flow_function = nozzle_flow_function(P0_13/P_0, gamma)
    bypass_nozzle_area = bypass_ratio*mdot*np.sqrt(T0_13)/(P0_13*fan_flow_function) \
        if fan_flow_function > 0 else 0.0

    # Empuxo bruto por kg/s de ar no núcleo: bocal do núcleo + bocal do fan
    u0_8, core_thrust = convergent_nozzle(
        P0_8, T0_8, gamma_8, P_0, nozzle_efficiency)
    ues, fan_thrust = convergent_nozzle(
        P0_13, T0_13, gamma, P_0, nozzle_efficiency)
    fgros = core_thrust + bypass_ratio*fan_thrust

    dram = u0*(1+bypass_ratio)
    fnet = fgros - dram
    fuel_air = combustor_fuel_air_ratio(
        T0_3, T0_4, combustion_chamber_efficiency, thermal_energy)

    # ####### Estimativa de Peso ##############################################
    ncomp = min(15, round(1+compressor_compression_rate/1.5))
    nturb = 2 + math.floor(ncomp/4)
    dfan = 293.02          # fan density
    dcomp = 293.02         # comp density
    dburn = 515.2          # burner density
    dturb = 515.2          # turbine density
    conv1 = 10.7639104167  # conversão de acore para ft**2

    weight = (4.4552*0.0932*acore*conv1*np.sqrt(acore*conv1/6.965) *
              ((1+bypass_ratio)*dfan*4 + dcomp*(ncomp-3) + 3*dburn + dturb*nturb))  # [N]

    # SUBROUTINE OUTPUTS
    # weightkgf = weight/9.8
    # tracaokgf = fnet*mdot/9.8  #[kgf]
    force = fnet*mdot  # [tracao em Newtons]
    idle_fuel_flow = IDLE_FUEL_FRACTION*design_fuel_flow * \
        P0_2/P0_2_design*np.sqrt(T0_2/T0_2_design)
    fuel_flow = max(fuel_air*mdot, idle_fuel_flow)*3600  # [kg/h]


    engine['performance_parameters'] = np.array([force, fuel_flow, 0, 0, 0, 0, 0, 0, weight,fgros],dtype=object)
    engine['total_pressures'] = np.array([P0_0, P0_1, P0_2, P0_3, P0_4, P0_5, P0_8, P0_13, P0_15],dtype=object)
    engine['total_temperatures'] = np.array([T0_0, T0_1, T0_2, T0_3, T0_4, T0_5, T0_8, T0_13, T0_15],dtype=object)
    engine['exit_areas'] = np.array([acore, a8, bypass_nozzle_area, 0, 0, 0, 0, 0, 0],dtype=object)
    engine['fuel_flows'] = np.array([mdot, mdot*bypass_ratio, 0, 0, 0, 0, 0, 0, 0],dtype=object)
    engine['gas_exit_speeds'] = np.array([u0_8, ues, 0, 0, 0, 0, 0, 0, 0],dtype=object)
    engine['rotation_speeds'] = np.array([N1A, N2A, 0, 0, 0, 0, 0, 0, 0],dtype=object)

    engine['fan_rotation'] = N1A
    engine['compressor_rotation'] = N2A

    return force, fuel_flow, vehicle


def solve_turbine_temperature_ratio(area_ratio, efficiency, gamma):
    """
    Razão de temperatura total numa turbina entre duas seções de vazão conhecida:
    area_ratio = sqrt(x)/pi(x), com x = T0_saída/T0_entrada.
    """
    if area_ratio <= 1:
        return 1.0                              # sem expansão
    c = -gamma/(gamma-1)
    return optimize.brentq(
        lambda x: area_ratio - np.sqrt(x)*(1-(1-x)/efficiency)**c,
        1 - efficiency + 1e-3, 1.0)


# =============================================================================
# MAIN
# =============================================================================

# =============================================================================
# TEST
# =============================================================================
# h = 457.2014
# mach = 0.388
# throttle_position = 0.95
# force, fuel_flow , vehicle = turbofan(h, mach, throttle_position)

# print(force)
# print(fuel_flow)
