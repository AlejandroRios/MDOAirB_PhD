"""
MDOAirB

Description:
    - This function performs the calculation process to obtain the time, fuel
    anddistance for one altitude step og the step integration process

Reference:
    - Reference: Blake, BOEING CO. Flight Operations Engineering -
    Jet Transport Performance Methods. 7th ed. Boeing Co., Everett,
    Estados Unidos, 1989
    - Chapter 30, page 30-11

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

from framework.Attributes.Atmosphere.atmosphere_ISA_deviation import atmosphere_ISA_deviation
# from framework.Attributes.Atmosphere.atmosphere import atmosphere
from framework.Attributes.Airspeed.airspeed import mach_to_V_tas
# from framework.Aerodynamics.aerodynamic_coefficients import zero_fidelity_drag_coefficient
from framework.Aerodynamics.aerodynamic_coefficients_ANN import aerodynamic_coefficients_ANN
# =============================================================================
# CLASSES
# =============================================================================

# =============================================================================
# FUNCTIONS
# =============================================================================
global GRAVITY
GRAVITY = 9.80665
ft_to_m = 0.3048


# B-46: com excesso de empuxo (T/W de até 1,3 em motores superdimensionados,
# ver B-45) o argumento do arco-seno passava de 1 e o ângulo virava NaN,
# derrubando o dimensionamento. O ângulo de trajetória fica limitado a
# MAX_PATH_ANGLE_DEG, valor típico de operação.
MAX_PATH_ANGLE_DEG = 15.0


def _path_angle(sin_gamma):
    limit = np.sin(np.radians(MAX_PATH_ANGLE_DEG))
    return np.arcsin(np.clip(sin_gamma, -limit, limit))

def rate_of_climb_calculation(thrust_to_weight, h, delta_ISA, mach, mass, vehicle, speed_schedule='cas'):
    """
    Description:
        - This function calculates the aircraft performance during climb by integrating
        in time the point mass equations of movement. 
    Inputs:
        - initial mass [kg]
        - mach - mach number_climb
        - climb_V_cas - calibrated airspeed during climb [kt]
        - delta_ISA - ISA temperature deviation [deg C] [C deg]
        - final_altitude [ft]
        - initial_altitude [ft]
        - vehicle - dictionary containing aircraft parameters dictionary
    Outputs:
        - final_distance [ft]
        - total_climb_time [min]
        - total_burned_fuel [kg]
        - final_altitude [ft]
    """
    aircraft = vehicle['aircraft']  
    wing = vehicle['wing']   
    wing_surface = wing['area']

    knots_to_feet_minute = 101.268
    knots_to_meters_second = 0.514444
    ft_to_m = 0.3048

    phase = "climb"

    V_tas = mach_to_V_tas(mach, h, delta_ISA)

    _, _, _, _, _, rho_ISA, _, _ = atmosphere_ISA_deviation(h, delta_ISA)

    CL = (2*mass*GRAVITY) / \
        (rho_ISA*((V_tas*knots_to_meters_second)**2)*wing_surface)
    CL = float(CL)

    # CD = zero_fidelity_drag_coefficient(aircraft_data, CL, phase)
    # Input for neural network: 0 for CL | 1 for alpha
    switch_neural_network = 0
    alpha_deg = 1
    CD_wing, _ = aerodynamic_coefficients_ANN(vehicle, h*ft_to_m, mach, CL,alpha_deg,switch_neural_network)
    
    friction_coefficient = wing['friction_coefficient']
    CD_ubrige = friction_coefficient * \
        (aircraft['wetted_area'] - wing['wetted_area']) / \
        wing['area']

    CD = CD_wing + CD_ubrige

    L_to_D = CL/CD

    D = 0.5*rho_ISA*(V_tas*knots_to_meters_second)**2 * wing_surface *CD



    # B-03: o fator depende do perfil voado (CAS constante ou Mach constante),
    # não do sinal do Mach, que é sempre positivo.
    if speed_schedule == 'cas':
        acceleration_factor, _ = acceleration_factor_calculation(
            h, delta_ISA, mach)
        # print('alt:',h)
        # print('LtoD:',L_to_D)
        # print('acelfac:',acceleration_factor)
        climb_path_angle = _path_angle(
            (thrust_to_weight - 1/(L_to_D))/(1 + acceleration_factor))
    else:
        _, acceleration_factor = acceleration_factor_calculation(
            h, delta_ISA, mach)
        climb_path_angle = _path_angle(
            (thrust_to_weight - 1/(L_to_D))/(1 + acceleration_factor))
        
    rate_of_climb = knots_to_feet_minute * V_tas * np.sin(climb_path_angle)

    T = thrust_to_weight*mass*GRAVITY
    climb_path_angle2 = (T - D)/(mass*GRAVITY)
    rate_of_climb2 = knots_to_feet_minute * V_tas * np.sin(climb_path_angle2)
    return rate_of_climb, V_tas, climb_path_angle


def acceleration_factor_calculation(h, delta_ISA, mach):
    """
    Description:
        - This function calculates the acceleration factor
    Inputs:
        - h
        - delta_ISA - ISA temperature deviation [deg C]
        - mach - mach number
    Outputs:
        - acceleration factor
    """
    # B-37: pela formulação de Blake, a razão é T_padrão(h)/T(h), que vale 1 na
    # ISA. A tropopausa, em altitude-pressão, não depende do desvio de ISA.
    tropopause = 36089.24

    _, _, _, T, _, _, _, _ = atmosphere_ISA_deviation(h, delta_ISA)
    T_std = T - delta_ISA
    temperature_ratio = T_std/T

    if h < tropopause:
        # For constant calibrated airspeed below the tropopause:
        acceleration_factor_V_CAS = (
            0.7*mach**2)*(phi_factor(mach) - 0.190263*temperature_ratio)
        # For constant Mach number below the tropopause:
        acceleration_factor_mach = (-0.13318*mach**2)*temperature_ratio
    else:
        # For constant calibrated airspeed above the tropopause:
        acceleration_factor_V_CAS = (0.7*mach**2)*phi_factor(mach)
        # For constant Mach number above the tropopause:
        acceleration_factor_mach = 0

    return acceleration_factor_V_CAS, acceleration_factor_mach


def phi_factor(mach):
    aux1 = (1 + 0.2*mach**2)**3.5 - 1
    aux2 = (0.7*mach**2) * (1 + 0.2*mach**2)**2.5
    return aux1/aux2
# =============================================================================
# MAIN
# =============================================================================

# =============================================================================
# TEST
# =============================================================================
# aircraft_data = baseline_aircraft()
